// Cache complete V in one sweep using an ID owner shared by eight records.
// CUDA 12.9: nvcc -O3 -std=c++17 -arch=sm_70 band_cache.cu -o band_cache
#define C32_PACKED_LIBRARY
#include "packed.cu"

#ifndef BURST
#define BURST 4
#endif
#ifndef MAP_CHUNK
#define MAP_CHUNK 32
#endif
#ifndef MAX_CAP
#define MAX_CAP 5536
#endif
#ifndef V_BANDS
#define V_BANDS 1
#endif
static_assert(V_BANDS==1 || V_BANDS==2);
constexpr U vbits=V_BANDS==1?0:1;
#ifndef U_BANDS
#define U_BANDS 2
#endif
static_assert(BURST>0 && BURST<=16);
static_assert(MAP_CHUNK>=1 && MAP_CHUNK<=256 && 256%MAP_CHUNK==0);
static_assert(U_BANDS==2 || U_BANDS==4);
constexpr U ubits=U_BANDS==2?1:2;
constexpr U cells=65536;
// One packet serves exactly eight IDs in a single CTA's contiguous
// 65,536-ID range. The owner byte plus the slab reconstructs the ID.
// 16 + 8 endpoint bytes, 16 ID bytes, 1 owner byte, 1 transient mask byte.
struct Buffers {
    uint4 *e0, *ids;
    uint2 *e1;
    unsigned char *owner, *flags;
};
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

__device__ __forceinline__ void put(Buffers b,U q,U owner,U x0,U x1,U x2,U x3,
       U x4,U x5,U x6,U x7,U i0,U i1,U i2,U i3,U i4,U i5,U i6,U i7){
    b.e0[q]=make_uint4(x0|(x1<<24),(x1>>8)|(x2<<16),(x2>>16)|(x3<<8),x4|(x5<<24));
    b.e1[q]=make_uint2((x5>>8)|(x6<<16),(x6>>16)|(x7<<8));
    b.ids[q]=make_uint4(i0|(i1<<16),i2|(i3<<16),i4|(i5<<16),i6|(i7<<16));
    b.owner[q]=static_cast<unsigned char>(owner);
}
// Padding repeats one valid pair because both presence and output use OR.
// It is never counted as additional survivors. This representation cannot
// be used for direct append without separately carrying the valid length.
template<bool tail> __device__ __forceinline__ void flush(U *counts,Buffers b,U cell,U cap,
        U x[][256],U i[][256],U h,U n,U *fail){
    U off=atomicAdd(counts+cell,1u);
    if(off>=cap){atomicOr(fail,1u);return;}
    U t=threadIdx.x;
    #define SLOT(j) (h+((tail && (j)>=n)?0:(j)))
    #define EIGHT(a) a[SLOT(0)][t],a[SLOT(1)][t],a[SLOT(2)][t],a[SLOT(3)][t],a[SLOT(4)][t],a[SLOT(5)][t],a[SLOT(6)][t],a[SLOT(7)][t]
    put(b,cell*cap+off,blockIdx.x,EIGHT(x),EIGHT(i));
    #undef EIGHT
    #undef SLOT
}
template<int side> __global__ void route(Key key,U firstSlab,U mask,U shift,U span,U band,
                     const U *live,U *counts,Buffers b,U cap,U *fail){
    __shared__ U x[16][256],i[16][256],used[256],page[256];
    U t=threadIdx.x,slab=firstSlab+blockIdx.y,first=slab*span+(blockIdx.x<<16);
    U chunk=min(span,65536u);
    used[t]=0;page[t]=0;
    __syncthreads();
    for(U step=0;step<chunk;step+=256*BURST){
        #pragma unroll
        for(U j=0;j<BURST;j++){
            U off=step+(j<<8)+t;
            if(off>=chunk) continue;
            U id=first+off;
            if constexpr(side) if(!(live[id>>5]&(1u<<(id&31)))) continue;
            U val=hash_ep<side>(key,id,mask);
            if constexpr(!side || V_BANDS==2) if((val>>(shift+8))!=band) continue;
            U p=(val>>shift)&255;
            val&=(1u<<shift)-1;
            U slot=atomicAdd(used+p,1u);
            if(slot<16){
                U s=slot^page[p]; x[s][p]=val;i[s][p]=off;
            }else{
                U cell=slab*256+p,q=atomicAdd(counts+cell,1u);
                if(q<cap) put(b,cell*cap+q,blockIdx.x,val,val,val,val,val,val,val,val,
                              off,off,off,off,off,off,off,off);
                else atomicOr(fail,1u);
            }
        }
        __syncthreads();
        U n=used[t],h=page[t];
        if(n>=8){
            flush<false>(counts,b,slab*256+t,cap,x,i,h,8,fail);
            used[t]=min(n,16u)-8;page[t]=h^8;
        }
        __syncthreads();
    }
    if(used[t]) flush<true>(counts,b,slab*256+t,cap,x,i,page[t],used[t],fail);
}

// Each map window covers MAP_CHUNK endpoint prefixes across every slab.
// Persist the byte masks until the second, ID-major traversal.
template<bool lookup> __global__ void visit(U start,U shift,const U *counts,Buffers b,U cap,U *map){
    U p=blockIdx.z,cell=blockIdx.y*256+(start+p);
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U idx=cell*cap+q,top=p<<shift,m=0;
    uint4 a=b.e0[idx];uint2 c=b.e1[idx];
    #define DO(xx,j) {U x=top|(xx); if constexpr(lookup){m|=((map[x>>5]>>(x&31))&1u)<<(j);}else atomicOr(map+(x>>5),1u<<((x&31)^1));}
    #define FOUR(l,d,r,j) DO((l)&0xffffffu,j) DO(((l)>>24)|(((d)&65535u)<<8),j+1) DO(((d)>>16)|(((r)&255u)<<16),j+2) DO((r)>>8,j+3)
    FOUR(a.x,a.y,a.z,0)
    FOUR(a.w,c.x,c.y,4)
    #undef FOUR
    #undef DO
    if constexpr(lookup) b.flags[idx]=static_cast<unsigned char>(m);
}
__global__ void emit(U first,U span,const U *counts,Buffers b,U cap,U *out){
    U slab=first+blockIdx.z,cell=slab*256+blockIdx.y;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U idx=cell*cap+q;
    U m=b.flags[idx];
    if(!m) return;
    U base=(slab*span)|(U(b.owner[idx])<<16);
    uint4 ids=b.ids[idx];
    #define ONE(ii,j) if(m&(1u<<(j))){U id=base|(ii); atomicOr(out+(id>>5),1u<<(id&31));}
    #define PAIR(v,j) ONE((v)&65535u,j) ONE((v)>>16,j+1)
    PAIR(ids.x,0)
    PAIR(ids.y,2)
    PAIR(ids.z,4)
    PAIR(ids.w,6)
    #undef PAIR
    #undef ONE
}
template<int side> void process(Key key,L n,U shift,U cap,U *live,U *counts,
                    Buffers b,U *map,U *out,U *fail,cudaEvent_t *e){
    U span=U(n/256),ctas=std::max(1u,span>>16);
    CU(cudaMemset(out,0,n/8));
    for(U band=0;band<(side?V_BANDS:U_BANDS);band++){
        U *bandCounts=counts+band*cells; CU(cudaMemset(bandCounts,0,cells*4));
        for(U s=0;s<256;s+=16)
            route<side><<<dim3(ctas,16),256>>>(key,s,U(n-1),shift,span,band,live,bandCounts,b,cap,fail);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[3*band]));
        dim3 grid((cap+255)/256,256,MAP_CHUNK);
        for(U p=0;p<256;p+=MAP_CHUNK){
            CU(cudaMemset(map,0,(1ull<<shift)*MAP_CHUNK/8));
            visit<false><<<grid,256>>>(p,shift,bandCounts,b,cap,map);
            CU(cudaGetLastError());
            visit<true><<<grid,256>>>(p,shift,bandCounts,b,cap,map);
            CU(cudaGetLastError());
        }
        CU(cudaEventRecord(e[3*band+1]));
        for(U s=0;s<256;s+=16)
            emit<<<dim3((cap+255)/256,256,16),256>>>(s,span,bandCounts,b,cap,out);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[3*band+2]));
    }
}

#ifndef CACHE_LIBRARY
int main(int argc,char**argv){
    if(argc<6||argc>8){
        fprintf(stderr,"usage: band_cache BITS K0 K1 K2 K3 [reps] [outputPrefix]\n");return 1;
    }
    const L bits=number(argv[1]), reps=argc>6?number(argv[6]):1;
    if(bits<16||bits>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<bits;
    const U shift=U(bits-8),cap=U(((MAX_CAP-64)*n)>>32)+64;
    const L records=L(cells)*cap,mapWords=n*MAP_CHUNK/(32*256);
    const L allCells=cells*(U_BANDS+V_BANDS);
    cudaDeviceProp prop{};CU(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"band_cache device=%s bits=%llu cap=%u allocation_bytes=%llu\n",
            prop.name,bits,cap,records*42+n/4+mapWords*4+allCells*4+12);
    Buffers b{allocate<uint4>(records),allocate<uint4>(records),allocate<uint2>(records),
              allocate<unsigned char>(records),allocate<unsigned char>(records)};
    U *counts=allocate<U>(allCells),*map=allocate<U>(mapWords),*fail=allocate<U>(1);
    U *u=allocate<U>(n/32),*v=allocate<U>(n/32);
    L *total=allocate<L>(1);
    std::vector<U> sizes(allCells);
    constexpr int phases=3*(U_BANDS+V_BANDS);
    cudaEvent_t ev[phases+1];
    for(auto &e:ev) CU(cudaEventCreate(&e));
    for(U r=0;r<reps;r++){
        CU(cudaEventRecord(ev[0]));CU(cudaMemset(fail,0,4));
        process<0>(k,n,shift-ubits,cap,nullptr,counts,b,map,u,fail,ev+1);
        process<1>(k,n,shift-vbits,cap,u,counts+cells*U_BANDS,b,map,v,fail,ev+1+3*U_BANDS);
        CU(cudaEventSynchronize(ev[phases]));
        U error;CU(cudaMemcpy(&error,fail,4,cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(sizes.data(),counts,allCells*4,cudaMemcpyDeviceToHost));
        L packets[2]={};U peak[2]={};
        for(U j=0;j<allCells;j++){
            int side=(j>=U_BANDS*cells);
            packets[side]+=sizes[j];peak[side]=std::max(peak[side],sizes[j]);
        }
        if(error){
            fprintf(stderr,"packet capacity %u exceeded: peak U=%u V=%u, no valid timing\n",cap,peak[0],peak[1]);
            return 3;
        }
        float ms[8]={};
        for(int i=0;i<phases;i++){
            float dt;CU(cudaEventElapsedTime(&dt,ev[i],ev[i+1]));
            ms[(i>=3*U_BANDS?3:0)+(i%3)]+=dt;
        }
        CU(cudaEventElapsedTime(ms+6,ev[0],ev[3*U_BANDS]));
        CU(cudaEventElapsedTime(ms+7,ev[0],ev[phases]));
        auto cnt=[&](U *data){
            CU(cudaMemset(total,0,8));
            pop<<<1024,256>>>(data,n/32,total);
            CU(cudaGetLastError());
            L value;CU(cudaMemcpy(&value,total,8,cudaMemcpyDeviceToHost));
            return value;
        };
        L uc=cnt(u),vc=cnt(v);
        if(8*packets[0]<n||8*packets[1]<uc) return 4;
        printf("{\"bits\":%llu,\"rep\":%u,\"bands_u\":%u,\"bands_v\":%u,\"burst\":%u,\"cap\":%u,\"peak_u\":%u,\"peak_v\":%u,\"padding_u\":%llu,\"padding_v\":%llu,\"u_count\":%llu,\"v_count\":%llu,\"scatter_u_ms\":%.4f,\"map_lookup_u_ms\":%.4f,\"emit_u_ms\":%.4f,\"scatter_v_ms\":%.4f,\"map_lookup_v_ms\":%.4f,\"emit_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",
              bits,r,U(U_BANDS),U(V_BANDS),U(BURST),cap,peak[0],peak[1],8*packets[0]-n,8*packets[1]-uc,uc,vc,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7]);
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

    CU(cudaFree(b.e0));CU(cudaFree(b.e1));CU(cudaFree(b.ids));
    CU(cudaFree(b.owner));CU(cudaFree(b.flags));CU(cudaFree(fail));
    CU(cudaFree(counts));CU(cudaFree(map));CU(cudaFree(u));
    CU(cudaFree(v));CU(cudaFree(total));return 0;
}

#endif
