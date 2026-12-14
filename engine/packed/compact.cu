// CUDA first-pair experiment with 256 per-CTA queues, 16-endpoint packets.
// Build alongside packed.cu with nvcc -O3 -std=c++17 -arch=sm_70 compact.cu -o compact
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifndef BURST
#define BURST 4
#endif
#ifndef CTAS
#define CTAS 320
#endif
#ifndef CAP_PCT
#define CAP_PCT 101
#endif
static_assert(BURST>=1 && BURST<=16 && CTAS>0 && CAP_PCT>0 && CAP_PCT<=120);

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
__device__ __forceinline__ void mark_partner(U *map, U x) {
    atomicOr(map+(x>>5),1u<<((x&31)^1u));
}

// Each source lane emits to a bucket by its high 8 bits. The bucket owner
// alternates between its two 16-entry pages. Any overflow, partial page or
// over-capacity packet is applied to the bitset directly instead of lost.
template<int side>
__global__ void queue_stage(Key key,U base,U chunk,U mask,U shift,const U* live,
                            U* counts,uint4 *data,U cap,U* map) {
    __shared__ U queue[32][256], used[256], page[256];
    const U t=threadIdx.x;
    used[t]=0;page[t]=0;
    __syncthreads();
    const U loops=(chunk+gridDim.x*256*BURST-1)/(gridDim.x*256*BURST);
    for(U step=0;step<loops;++step){
        #pragma unroll
        for(int j=0;j<BURST;j++){
            U off=(((step*BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=chunk) continue;
            const U i=base+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
            const U x=hash_ep<side>(key,i,mask), prefix=x>>shift;
            U slot=atomicAdd(used+prefix,1u);
            if(slot<32) queue[slot^page[prefix]][prefix]=x&0xffffffu;
            else mark_partner(map,x);
        }
        __syncthreads();
        const U n=used[t],front=page[t];
        if(n>=16){
            U q=atomicAdd(counts+t,1u);
            if(q<cap){
                uint4 a,b,c;
                #pragma unroll
                for(int j=0;j<4;j++){
                    U w=queue[front+j*4][t],x=queue[front+j*4+1][t];
                    U y=queue[front+j*4+2][t],z=queue[front+j*4+3][t];
                    U l=w|(x<<24),m=(x>>8)|(y<<16),r=(y>>16)|(z<<8);
                    if(j==0){a.x=l;a.y=m;a.z=r;}
                    if(j==1){a.w=l;b.x=m;b.y=r;}
                    if(j==2){b.z=l;b.w=m;c.x=r;}
                    if(j==3){c.y=l;c.z=m;c.w=r;}
                }
                U addr=(t*cap+q)*3;
                data[addr]=a; data[addr+1]=b; data[addr+2]=c;
            }else{
                for(U j=0;j<16;++j) mark_partner(map,(t<<shift)|queue[front+j][t]);
            }
            used[t]=min(n,32u)-16; page[t]=front^16;
        }
        __syncthreads();
    }
    // The second half can be exactly full when 32 or more lanes append at once.
    for(U j=0;j<used[t];++j) mark_partner(map,(t<<shift)|queue[page[t]+j][t]);
}

__device__ __forceinline__ void consume4(U *map,U top,U a,U b,U c){
    mark_partner(map,top|(a&0xffffff));
    mark_partner(map,top|((a>>24)|((b&0xffff)<<8)));
    mark_partner(map,top|((b>>16)|((c&255)<<16)));
    mark_partner(map,top|(c>>8));
}
__global__ void consume(U prefix,U shift,const U *counts,const uint4 *data,U cap,U *map){
    const U t=prefix+blockIdx.y,top=t<<shift;
    const U j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=min(cap,counts[t])) return;
    const U addr=(t*cap+j)*3;
    const uint4 a=data[addr], b=data[addr+1], c=data[addr+2];
    consume4(map,top,a.x,a.y,a.z); consume4(map,top,a.w,b.x,b.y);
    consume4(map,top,b.z,b.w,c.x); consume4(map,top,c.y,c.z,c.w);
}

#ifndef ORDER_BURST
#define ORDER_BURST 5
#endif
#ifndef ORDER_CTA
#define ORDER_CTA 16
#endif
#ifndef ORDER_SLABS
#define ORDER_SLABS 1
#endif
static_assert((ORDER_SLABS&(ORDER_SLABS-1))==0 && ORDER_SLABS<=16 && ORDER_SLABS>0);
__device__ __forceinline__ void admit(U x,U i,const U *map,U *out) {
    if((map[x>>5]>>(x&31))&1u) atomicOr(out+(i>>5),1u<<(i&31));
}


// Each cell implies the high ID byte via its slab. Pack 16 local IDs
// into three 128-bit writes. Any spill is checked against the finished
// endpoint map immediately. No insertion order is assumed on replay.
#ifndef ROUTE_SLABS
#define ROUTE_SLABS 16
#endif
#ifndef COMPACT_LOAD
#define COMPACT_LOAD 0
#endif
#ifndef COMPACT_FUSE
#define COMPACT_FUSE 0
#endif
static_assert(ROUTE_SLABS>=1 && ROUTE_SLABS<=16 && ROUTE_SLABS%ORDER_SLABS==0 && 16%ROUTE_SLABS==0);
static_assert(ORDER_BURST>0 && ORDER_BURST<=16 && ORDER_CTA>0);
template<int side> __global__ void route(Key key,U base,U mask,U shift,U span,
                  const U *live,U *counts,uint4 *data,U cap,const U *map,U *out) {
    __shared__ U ids[32][256],used[256],page[256];
    const U t=threadIdx.x,slab=blockIdx.y,first=base+slab*span;
    used[t]=0;page[t]=0;
    __syncthreads();
    const U loops=(span+gridDim.x*256*ORDER_BURST-1)/(gridDim.x*256*ORDER_BURST);
    for(U step=0;step<loops;step++){
        #pragma unroll
        for(int j=0;j<ORDER_BURST;j++){
            U off=(((step*ORDER_BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=span) continue;
            U i=first+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
            U x=hash_ep<side>(key,i,mask),p=x>>shift;
            U slot=atomicAdd(used+p,1u);
            if(slot<32) ids[slot^page[p]][p]=off;
            else admit(x,i,map,out);
        }
        __syncthreads();
        U n=used[t],h=page[t];
        if(n>=16){
            U cell=slab*256+t;
            U q=atomicAdd(counts+cell,1u);
            if(q<cap){
                uint4 a,b,c;
                #pragma unroll
                for(int j=0;j<4;j++){
                    U w=ids[h+j*4][t],x=ids[h+j*4+1][t];
                    U y=ids[h+j*4+2][t],z=ids[h+j*4+3][t];
                    U l=w|(x<<24),m=(x>>8)|(y<<16),r=(y>>16)|(z<<8);
                    if(j==0){a.x=l;a.y=m;a.z=r;}
                    if(j==1){a.w=l;b.x=m;b.y=r;}
                    if(j==2){b.z=l;b.w=m;c.x=r;}
                    if(j==3){c.y=l;c.z=m;c.w=r;}
                }
                U addr=(cell*cap+q)*3;
                data[addr]=a; data[addr+1]=b; data[addr+2]=c;
            }else for(U j=0;j<16;++j){
                U i=first+ids[h+j][t];
                admit(hash_ep<side>(key,i,mask),i,map,out);
            }
            used[t]=min(n,32u)-16;page[t]=h^16;
        }
        __syncthreads();
    }
    for(U j=0;j<used[t];j++){
        U i=first+ids[page[t]+j][t];
        admit(hash_ep<side>(key,i,mask),i,map,out);
    }
}

// All 32 lanes participate even when the last packet is partial. A warp
// consumes 24 adjacent words. The high input to the funnel shift is unused
// when a lane's offset is 0 or 8. Clamp it on lane 31 for bounded access.
__device__ __forceinline__ U recover(const U *pack,U index,U valid) {
    U lane=threadIdx.x&31, bit=(lane*24)&31;
    U j=lane*3/4;
    U group=(index>>5)*24;
#if COMPACT_LOAD == 0
    U r=lane<(valid*3/4)?pack[group+lane]:0;
    U lo=__shfl_sync(0xffffffffu,r,j);
    U hi=__shfl_sync(0xffffffffu,r,j+1);
#else
    U lo=lane<valid?pack[group+j]:0;
    U hi=lane<valid && bit>8?pack[group+j+1]:0;
#endif
    return __funnelshift_r(lo,hi,bit)&0xffffffu;
}

template<int side> __global__ void lookup_mask(Key key,U base,U span,U mask,const U *counts,
            const U *data,U cap,const U *map,U *flags,U *out){
    U slab=blockIdx.y,cell=slab*256+blockIdx.z;
    U start=blockIdx.x*blockDim.x+(threadIdx.x&~31u);
    U total=16*min(cap,counts[cell]);
    if(start>=total) return;
    U valid=min(total-start,32u);
    U index=cell*cap*16+start;
    U i=base+slab*span+recover(data,index,valid);
    bool pass=false;
    if((threadIdx.x&31)<valid){
        U x=hash_ep<side>(key,i,mask);
        pass=(map[x>>5]>>(x&31))&1u;
    }
    if constexpr(COMPACT_FUSE){
        if(pass) atomicOr(out+(i>>5),1u<<(i&31));
    }else{
        U bits=__ballot_sync(0xffffffffu,pass);
        if(!(threadIdx.x&31)) flags[index>>5]=bits;
    }
}
__global__ void write_mask(U base,U span,const U *counts,const U *data,U cap,const U *flags,U *out){
    U slab=blockIdx.z*ORDER_SLABS+(blockIdx.y%ORDER_SLABS);
    U cell=slab*256+blockIdx.y/ORDER_SLABS;
    U start=blockIdx.x*blockDim.x+(threadIdx.x&~31u);
    U total=16*min(cap,counts[cell]);
    if(start>=total) return;
    U index=cell*cap*16+start;
    U bits=flags[index>>5];
    if(!bits) return;
    U i=base+slab*span+recover(data,index,min(total-start,32u));
    if((bits>>(threadIdx.x&31))&1u) atomicOr(out+(i>>5),1u<<(i&31));
}
#ifndef STAGE_PASSES
#define STAGE_PASSES 1
#endif
static_assert(STAGE_PASSES==1 || STAGE_PASSES==2 || STAGE_PASSES==4);
template<int side> void process(Key key,L n,U shift,U cap,U* live,U* counts,uint4* data,
                                 U* map,U *out,cudaEvent_t *e){
    CU(cudaMemset(map,0,n/8));
    L window=n/STAGE_PASSES, chunk=std::min(1ull<<28,window);
    for(L start=0;start<n;start+=window){
    CU(cudaMemset(counts,0,256*4));
    for(L i=start;i<start+window;i+=chunk)
        queue_stage<side><<<std::min(U(CTAS),std::max(1u,U(chunk>>16))),256>>>(key,U(i),U(chunk),U(n-1),shift,live,counts,data,cap,map);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[0]));
    for(U i=0;i<256;i+=16) consume<<<dim3((cap+255)/256,16),256>>>(i,shift,counts,data,cap,map);
    }
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[1]));
    CU(cudaMemset(out,0,n/8));
    U span=U(n/256);

    constexpr U cells=ROUTE_SLABS*256;
    // 48 bytes of packet payload, two of flags. Even capacity aligns warps.
    U cap2=std::min(U((48ull*256*cap)/(cells*50)),span/4096+span/65536+2)&~1u;
    U *flags=reinterpret_cast<U*>(data+3ull*cells*cap2);
    for(L i=0;i<n;i+=L(ROUTE_SLABS)*span){
        CU(cudaMemset(counts,0,cells*4));
        route<side><<<dim3(std::min(U(ORDER_CTA),std::max(1u,span>>16)),ROUTE_SLABS),256>>>(key,U(i),U(n-1),shift,span,live,counts,data,cap2,map,out);
        CU(cudaGetLastError());
        if(!cap2) continue;
        U blocks=(16*cap2+255)/256;
        lookup_mask<side><<<dim3(blocks,ROUTE_SLABS,256),256>>>(key,U(i),span,U(n-1),counts,(const U*)data,cap2,map,flags,out);
        CU(cudaGetLastError());
        if constexpr(!COMPACT_FUSE){
            write_mask<<<dim3(blocks,256*ORDER_SLABS,ROUTE_SLABS/ORDER_SLABS),256>>>(U(i),span,counts,(const U*)data,cap2,flags,out);
            CU(cudaGetLastError());
        }
    }
    CU(cudaEventRecord(e[2]));
}
#ifndef ORDERED_LIBRARY
int main(int argc,char**argv){
    if(argc<6 || argc>8){
        fprintf(stderr,"usage: compact BITS K0 K1 K2 K3 [reps] [outputPrefix]\n"); return 1;
    }
    const L b=number(argv[1]), reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-8), cap=U((n>>12)*CAP_PCT/100/STAGE_PASSES+16);
    cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"compact device=%s bits=%llu cap=%u burst=%u allocation_bytes=%llu\n",prop.name,b,cap,U(BURST),48ull*256*cap+3*n/8+16384+8);
    U *counts=allocate<U>(4096), *map=allocate<U>(n/32);
    U *u=allocate<U>(n/32), *v=allocate<U>(n/32);
    L *total=allocate<L>(1);
    auto *data=allocate<uint4>(3ull*256*cap);
    cudaEvent_t ev[7];
    for(auto &e:ev) CU(cudaEventCreate(&e));
    for(U r=0;r<reps;r++){
        CU(cudaEventRecord(ev[0]));
        process<0>(k,n,shift,cap,nullptr,counts,data,map,u,ev+1);
        process<1>(k,n,shift,cap,u,counts,data,map,v,ev+4);
        CU(cudaEventSynchronize(ev[6]));
        float ms[8];
        for(int j=0;j<6;j++) CU(cudaEventElapsedTime(ms+j,ev[j],ev[j+1]));
        CU(cudaEventElapsedTime(ms+6,ev[0],ev[3]));
        CU(cudaEventElapsedTime(ms+7,ev[0],ev[6]));
        auto cnt=[&](U* data){
            CU(cudaMemset(total,0,8));
            pop<<<1024,256>>>(data,n/32,total);
            CU(cudaGetLastError());
            L result; CU(cudaMemcpy(&result,total,8,cudaMemcpyDeviceToHost));
            return result;
        };
        L uc=cnt(u), vc=cnt(v);
        printf("{\"bits\":%llu,\"rep\":%u,\"burst\":%u,\"ctas\":%u,\"u_count\":%llu,\"v_count\":%llu,\"scatter_u_ms\":%.4f,\"bitmap_u_ms\":%.4f,\"route_gather_u_ms\":%.4f,\"scatter_v_ms\":%.4f,\"bitmap_v_ms\":%.4f,\"route_gather_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",b,r,U(BURST),U(CTAS),uc,vc,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7]);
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
    CU(cudaFree(counts));  CU(cudaFree(map)); CU(cudaFree(u));
    CU(cudaFree(v)); CU(cudaFree(total)); CU(cudaFree(data)); return 0;
}

#endif
