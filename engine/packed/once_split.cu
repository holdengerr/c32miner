// Split lookup/emit in endpoint bands. Each side regenerates the full domain per band.
// CUDA 12.9: nvcc -O3 -std=c++17 -arch=sm_70 once_split.cu -o once_split
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifndef BURST
#define BURST 4
#endif
#ifndef CTAS
#define CTAS 20
#endif
#ifndef BANDS
#define BANDS 2
#endif
#ifndef SLABS
#define SLABS 1
#endif
static_assert(BANDS==2 || BANDS==4 || BANDS==8);
static_assert(BURST>0 && BURST<=16 && CTAS>0);
static_assert(SLABS>0 && SLABS<=16 && (SLABS&(SLABS-1))==0);
constexpr U bandbits=BANDS==2?1:BANDS==4?2:3;
// For at least two bands, the low endpoint fragment has at most 23 bits.
// Bit 23 marks padding. It must be tested BEFORE prefix reconstruction,
// because a reconstructed valid endpoint may itself have bit 23 set.
constexpr U invalid=0x800000;
template<int side> __device__ __forceinline__ U hash_ep(Key k,U i,U mask) {
    const L m=2ull*i+side;
    k.d^=m;
    #pragma unroll
    for(int j=0;j<6;j++){
        if(j==2){k.a^=m; k.c^=255;}
        round_sip(k.a,k.b,k.c,k.d);
    }
    return U(k.a^k.b^k.c^k.d)&mask;
}
__device__ __forceinline__ void packet(U *counts,uint4 *data,U cell,U cap,
                U xx[][256],U ii[][256],U h,U n,U *fail) {
    const U t=threadIdx.x;
    const U q=atomicAdd(counts+cell,1u);
    if(q>=cap){atomicOr(fail,1u);return;}
    uint4 a,b,c;
    #pragma unroll
    for(U j=0;j<4;j++){
        U k=h+2*j;
        U x=(2*j<n)?xx[k][t]:invalid;
        U y=(2*j+1<n)?xx[k+1][t]:invalid;
        U i=(2*j<n)?ii[k][t]:0;
        U d=(2*j+1<n)?ii[k+1][t]:0;
        U l=x|(i<<24),m=(i>>8)|(y<<16),r=(y>>16)|(d<<8);
        if(j==0){a.x=l;a.y=m;a.z=r;}
        if(j==1){a.w=l;b.x=m;b.y=r;}
        if(j==2){b.z=l;b.w=m;c.x=r;}
        if(j==3){c.y=l;c.z=m;c.w=r;}
    }
    U addr=(cell*cap+q)*3;
    data[addr]=a; data[addr+1]=b; data[addr+2]=c;
}
// Packet overflow path is exact even for heavily skewed data. Exhausted
// global capacity invalidates the iteration, never a silently dropped edge.
template<int side> __global__ void route(Key key,U firstSlab,U mask,U shift,U span,U band,
                  const U *live,U *counts,uint4 *data,U cap,U *fail) {
    __shared__ U xx[16][256],ii[16][256],used[256],page[256];
    U t=threadIdx.x,slab=firstSlab+blockIdx.y;
    used[t]=0;page[t]=0;
    __syncthreads();
    U loops=(span+gridDim.x*256*BURST-1)/(gridDim.x*256*BURST);
    for(U step=0;step<loops;step++){
        #pragma unroll
        for(int j=0;j<BURST;j++){
            U off=(((step*BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=span) continue;
            U i=slab*span+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
            U x=hash_ep<side>(key,i,mask);
            if((x>>(shift+8))!=band) continue;
            U p=(x>>shift)&255;
            x&=(1u<<shift)-1;
            U slot=atomicAdd(used+p,1u);
            if(slot<16){
                U s=slot^page[p]; xx[s][p]=x; ii[s][p]=off;
            }else{
                U cell=slab*256+p;
                U q=atomicAdd(counts+cell,1u);
                if(q<cap){
                    U a=(cell*cap+q)*3;
                    // One valid record, seven invalid endpoint markers.
                    data[a]=make_uint4(x|(off<<24),off>>8,128,invalid);
                    data[a+1]=make_uint4(0,128,invalid,0);
                    data[a+2]=make_uint4(128,invalid,0,128);
                }else atomicOr(fail,1u);
            }
        }
        __syncthreads();
        U n=used[t],h=page[t];
        if(n>=8){
            packet(counts,data,slab*256+t,cap,xx,ii,h,8,fail);
            used[t]=min(n,16u)-8; page[t]=h^8;
        }
        __syncthreads();
    }
    if(used[t]) packet(counts,data,slab*256+t,cap,xx,ii,page[t],used[t],fail);
}

__device__ __forceinline__ void mark(U *map,U top,U fragment) {
    if(fragment&invalid) return;
    U x=top|fragment;
    atomicOr(map+(x>>5),1u<<((x&31)^1u));
}
// Every prefix map is built across all 256 natural-ID slabs.
__global__ void build_map(U start,U shift,const U *counts,const uint4 *data,U cap,U *map){
    U p=start+blockIdx.z,cell=blockIdx.y*256+p;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U top=p<<shift,addr=(cell*cap+q)*3;
    uint4 a=data[addr],b=data[addr+1],c=data[addr+2];
    #define PAIR(l,m,r) mark(map,top,(l)&0xffffffu); mark(map,top,((m)>>16)|(((r)&255u)<<16))
    PAIR(a.x,a.y,a.z);
    PAIR(a.w,b.x,b.y);
    PAIR(b.z,b.w,c.x);
    PAIR(c.y,c.z,c.w);
    #undef PAIR
}

// The one-byte flag array is written once per packet, including all-zero
// masks. It need not be cleared because both traversals use the same count.
__global__ void masks(U start,U shift,const U *counts,const uint4 *data,U cap,
                       const U *map,unsigned char *flags) {
    U p=start+blockIdx.z, cell=blockIdx.y*256+p;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U packet=cell*cap+q,addr=packet*3,top=p<<shift;
    uint4 a=data[addr],b=data[addr+1],c=data[addr+2];
    U mask=0;
    #define TEST(xx,idx) {U x=(xx); if(!(x&invalid)){x|=top; mask|=((map[x>>5]>>(x&31))&1u)<<(idx);}}
    #define PAIR(l,m,r,j) TEST((l)&0xffffffu,j) TEST(((m)>>16)|(((r)&255u)<<16),j+1)
    PAIR(a.x,a.y,a.z,0)
    PAIR(a.w,b.x,b.y,2)
    PAIR(b.z,b.w,c.x,4)
    PAIR(c.y,c.z,c.w,6)
    #undef PAIR
    #undef TEST
    flags[packet]=static_cast<unsigned char>(mask);
}
__global__ void output_masks(U start,U span,const U *counts,const uint4 *data,U cap,
                             const unsigned char *flags,U *out){
    U slab=start+blockIdx.z*SLABS+blockIdx.y%SLABS;
    U cell=slab*256+blockIdx.y/SLABS;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U packet=cell*cap+q,addr=packet*3,base=slab*span;
    U mask=flags[packet];
    if(!mask) return;
    uint4 a=data[addr],b=data[addr+1],c=data[addr+2];
    #define WRITE(ii,idx) if(mask&(1u<<(idx))){U i=base|(ii);atomicOr(out+(i>>5),1u<<(i&31));}
    #define PAIR(l,m,r,j) WRITE(((l)>>24)|(((m)&65535u)<<8),j) WRITE((r)>>8,j+1)
    PAIR(a.x,a.y,a.z,0)
    PAIR(a.w,b.x,b.y,2)
    PAIR(b.z,b.w,c.x,4)
    PAIR(c.y,c.z,c.w,6)
    #undef PAIR
    #undef WRITE
}

// The first V trim sees about 63.2% of the initial population. Reserve over
// ten standard deviations of margin at C32, plus CTA tails. Limits are still
// enforced for every enqueue. Both unit and result are packets per cell.
constexpr U direct_cap(U expected) { return (expected*67u+99u)/100u+110u; }

#ifdef BAND_DIRECT
// Direct V1 output. One lane per natural ID, 32 per warp and one reservation
// per 256-record block. Tail lanes participate in collectives but never load
// padding or write entries. Output order is unspecified, identity is exact.
__global__ void emit_ids(U first,U span,const U *counts,const uint4 *data,U cap,
                         const unsigned char *flags,U *ids,U *counter,U limit,U *fail,const U *map,U shift){
#ifdef BAND_FUSE
    const U slab=blockIdx.y;
    const U prefix=first+blockIdx.z;
    const U cell=slab*256+prefix;
#else
    const U slab=first+blockIdx.z*SLABS+blockIdx.y%SLABS;
    const U cell=slab*256+blockIdx.y/SLABS;
#endif
    const U n=8u*min(cap,counts[cell]);
    if(blockIdx.x*256>=n) return;
    U lane=threadIdx.x&31,warp=threadIdx.x>>5;
    U j=blockIdx.x*256+threadIdx.x;
    U q=cell*cap+(j>>3);
#ifdef BAND_FUSE
    bool keep=false;
    if(j<n){
        const U *rec=reinterpret_cast<const U*>(data)+q*12+3*((j>>1)&3);
        U x=(j&1)?((rec[1]>>16)|((rec[2]&255u)<<16)):(rec[0]&0xffffffu);
        if(!(x&invalid)){
            x|=prefix<<shift;
            keep=(map[x>>5]>>(x&31))&1u;
        }
    }
#else
    bool keep=j<n && (flags[q]&(1u<<(j&7u)));
#endif
    U valid=__ballot_sync(0xffffffffu,keep);
    U rank=__popc(valid&((1u<<lane)-1u));
    __shared__ U starts[8];
    if(!lane) starts[warp]=__popc(valid);
    __syncthreads();
    if(!warp){
        U value=lane<8?starts[lane]:0;
        #pragma unroll
        for(int step=1;step<=4;step*=2){
            U prev=__shfl_up_sync(0xffffffffu,value,step);
            if(lane>=U(step)) value+=prev;
        }
        U start=0;
        if(lane==7 && value){
            start=atomicAdd(counter,value);
            if(start>limit || value>limit-start) atomicOr(fail,2u);
        }
        start=__shfl_sync(0xffffffffu,start,7);
        if(lane<8) starts[lane]=start+value-starts[lane];
    }
    __syncthreads();
    if(!keep) return;
    U dest=starts[warp]+rank;
    if(dest>=limit) return;
    const U *pair=reinterpret_cast<const U*>(data)+q*12+3*((j>>1)&3);
    U off=(j&1)?(pair[2]>>8):((pair[0]>>24)|((pair[1]&65535u)<<8));
    ids[dest]=slab*span+off;
}
#ifndef BAND_LIBRARY
// Diagnostic bitmap reconstruction is excluded from UV timing. Reuse packet
// space after all V bands complete to avoid allocating a separate V bitmap.
__global__ void ids_to_bits(const U* ids,U count,U *bits){
    U j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<count){U i=ids[j]; atomicOr(bits+(i>>5),1u<<(i&31));}
}
#endif
#endif

template<int side> void process(Key key,L n,U shift,U cap,U* live,U* counts,uint4* data,
                              U* map,U *out,U *fail,unsigned char *flags,cudaEvent_t *e,U *counter=nullptr,U limit=0){
    U span=U(n>>8),ctas=std::min(U(CTAS),std::max(1u,span>>16));
    // Output accumulates across disjoint endpoint bands. A parity partner
    // always belongs to the same band, so each map is independent.
#ifdef BAND_DIRECT
    if constexpr(side==1){
        if(!counter || !limit) {fprintf(stderr,"BAND_DIRECT needs a counter and ID capacity\n");exit(1);}
        CU(cudaMemset(counter,0,sizeof(U)));
    }else
#endif
    CU(cudaMemset(out,0,n/8));
    for(U b=0;b<BANDS;b++){
        CU(cudaMemset(counts,0,65536*4));
        CU(cudaMemset(map,0,n/(BANDS*8)));
        for(U s=0;s<256;s+=16)
            route<side><<<dim3(ctas,16),256>>>(key,s,U(n-1),shift,span,b,live,counts,data,cap,fail);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[4*b]));
        const dim3 major((cap+255)/256,256,16);
        for(U p=0;p<256;p+=16)
            build_map<<<major,256>>>(p,shift,counts,data,cap,map);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[4*b+1]));
#if defined(BAND_FUSE) && defined(BAND_DIRECT)
        if constexpr(side==0)
#endif
        for(U p=0;p<256;p+=16)
            masks<<<major,256>>>(p,shift,counts,data,cap,map,flags);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[4*b+2]));
#ifdef BAND_DIRECT
        if constexpr(side==1){
            for(U s=0;s<256;s+=16)
#ifdef BAND_FUSE
                emit_ids<<<dim3((8*cap+255)/256,256,16),256>>>(s,span,counts,data,cap,flags,out,counter,limit,fail,map,shift);
#else
                emit_ids<<<dim3((8*cap+255)/256,256*SLABS,16/SLABS),256>>>(s,span,counts,data,cap,flags,out,counter,limit,fail,map,shift);
#endif
        }else
#endif
        for(U s=0;s<256;s+=16)
            output_masks<<<dim3((cap+255)/256,256*SLABS,16/SLABS),256>>>(s,span,counts,data,cap,flags,out);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[4*b+3]));
    }
}

#ifndef BAND_LIBRARY
int main(int argc,char**argv){
    if(argc<6 || argc>8){
        fprintf(stderr,"usage: once_split BITS K0 K1 K2 K3 [reps] [outputPrefix]\n"); return 1;
    }
    const L b=number(argv[1]), reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-8-bandbits), expected=U(n/(65536*BANDS*8)), cap=expected+expected/20+48;
    cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
    const L packet_bytes=48ull*65536*cap;
#ifdef BAND_DIRECT
    const U limit=U(std::min(n,1300000000ull));
    const U vcap=direct_cap(expected);
    const L arena_bytes=std::max(packet_bytes,4ull*limit+48ull*65536*vcap);
    const L alloc_bytes=arena_bytes+n/8+n/(8*BANDS)+65536ull*std::max(cap,vcap)+262144+16;
    U *counter=allocate<U>(1);
#else
    const L arena_bytes=packet_bytes;
    const L alloc_bytes=arena_bytes+(2*n+n/BANDS)/8+65536ull*cap+262144+12;
#endif
    fprintf(stderr,"once_split device=%s bits=%llu cap=%u burst=%u bands=%u allocation_bytes=%llu\n",prop.name,b,cap,U(BURST),U(BANDS),alloc_bytes);
    U *counts=allocate<U>(65536), *map=allocate<U>(n/(32*BANDS)), *fail=allocate<U>(1);
    U *u=allocate<U>(n/32);
    L *total=allocate<L>(1);
    auto *data=allocate<uint4>(arena_bytes/16);
#ifdef BAND_DIRECT
    U *ids=reinterpret_cast<U*>(data);
    auto *pack_v=reinterpret_cast<uint4*>(ids+limit);
    U *v=reinterpret_cast<U*>(pack_v);
#else
    U *v=allocate<U>(n/32);
#endif
    auto *flags=allocate<unsigned char>(65536ull*
#ifdef BAND_DIRECT
        std::max(cap,vcap)
#else
        cap
#endif
    );
    cudaEvent_t ev[8*BANDS+1];
    for(auto &e:ev) CU(cudaEventCreate(&e));
    for(U r=0;r<reps;r++){
        CU(cudaEventRecord(ev[0])); CU(cudaMemset(fail,0,4));
        process<0>(k,n,shift,cap,nullptr,counts,data,map,u,fail,flags,ev+1);
#ifdef BAND_DIRECT
        process<1>(k,n,shift,vcap,u,counts,pack_v,map,ids,fail,flags,ev+1+4*BANDS,counter,limit);
#else
        process<1>(k,n,shift,cap,u,counts,data,map,v,fail,flags,ev+1+4*BANDS);
#endif
        CU(cudaEventSynchronize(ev[8*BANDS]));
        U error; CU(cudaMemcpy(&error,fail,4,cudaMemcpyDeviceToHost));
        if(error){fprintf(stderr,"capacity exceeded (bitmask %u), no valid timing\n",error);return 3;}
        float ms[10]={};
        for(int side=0;side<2;side++) for(int band=0;band<BANDS;band++) for(int stage=0;stage<4;stage++){
            int i=(side*BANDS+band)*4+stage;
            float dt; CU(cudaEventElapsedTime(&dt,ev[i],ev[i+1]));
            ms[side*4+stage]+=dt;
        }
        CU(cudaEventElapsedTime(ms+8,ev[0],ev[4*BANDS]));
        CU(cudaEventElapsedTime(ms+9,ev[0],ev[8*BANDS]));
        auto cnt=[&](U* data){
            CU(cudaMemset(total,0,8));
            pop<<<1024,256>>>(data,n/32,total);
            CU(cudaGetLastError());
            L result; CU(cudaMemcpy(&result,total,8,cudaMemcpyDeviceToHost));
            return result;
        };
        L uc=cnt(u);
#ifdef BAND_DIRECT
        U id_count=0;
        CU(cudaMemcpy(&id_count,counter,sizeof(U),cudaMemcpyDeviceToHost));
        L vc=id_count;
        if(argc>7 && r+1==reps){
            CU(cudaMemset(v,0,n/8));
            if(id_count) ids_to_bits<<<(id_count+255)/256,256>>>(ids,id_count,v);
            CU(cudaGetLastError());
            if(cnt(v)!=vc){fprintf(stderr,"direct ID count mismatch\n");return 4;}
        }
#else
        L vc=cnt(v);
#endif
        printf("{\"bits\":%llu,\"rep\":%u,\"bands\":%u,\"burst\":%u,\"ctas\":%u,\"slabs\":%u,\"u_count\":%llu,\"v_count\":%llu,\"scatter_u_ms\":%.4f,\"bitmap_u_ms\":%.4f,\"lookup_u_ms\":%.4f,\"emit_u_ms\":%.4f,\"gather_u_ms\":%.4f,\"scatter_v_ms\":%.4f,\"bitmap_v_ms\":%.4f,\"lookup_v_ms\":%.4f,\"emit_v_ms\":%.4f,\"gather_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",
               b,r,U(BANDS),U(BURST),U(CTAS),U(SLABS),uc,vc,
               ms[0],ms[1],ms[2],ms[3],ms[2]+ms[3],ms[4],ms[5],ms[6],ms[7],ms[6]+ms[7],ms[8],ms[9]);
        fflush(stdout);
    }
    if(argc>7){
        for(int side=0;side<2;side++){
            char path[4096]; int len=snprintf(path,sizeof(path),"%s.%c.bin",argv[7],side?'v':'u');
            if(len<0||len>=int(sizeof(path))) return 5;
            FILE *f=fopen(path,"wb");
            if(!f){perror(path);return 5;}
            std::vector<U> h(1<<20);
            for(L j=0;j<n/32;j+=h.size()){
                size_t span=size_t(std::min<L>(n/32-j,h.size()));
                CU(cudaMemcpy(h.data(),(side?v:u)+j,span*4,cudaMemcpyDeviceToHost));
                if(fwrite(h.data(),4,span,f)!=span) return 5;
            }
            if(fclose(f)) return 5;
        }
    }
    for(auto e:ev) CU(cudaEventDestroy(e));
    CU(cudaFree(flags)); CU(cudaFree(fail)); CU(cudaFree(counts));  CU(cudaFree(map)); CU(cudaFree(u));
#ifdef BAND_DIRECT
    CU(cudaFree(counter));
#else
    CU(cudaFree(v));
#endif
    CU(cudaFree(total)); CU(cudaFree(data)); return 0;
}

#endif
