// Two GPUs, each owns half the IDs. Exchange partial endpoint bitmaps.
// CUDA 12.9: nvcc -O3 -std=c++17 -arch=sm_70 peer.cu -o peer
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifndef BURST
#define BURST 4
#endif
#ifndef CTAS
#define CTAS 20
#endif

#ifndef SLABS
#define SLABS 1
#endif

static_assert(BURST>0 && BURST<=16 && CTAS>0);
static_assert(SLABS>0 && SLABS<=16 && (SLABS&(SLABS-1))==0);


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
        U x=(2*j<n)?xx[k][t]:xx[h][t];
        U y=(2*j+1<n)?xx[k+1][t]:xx[h][t];
        U i=(2*j<n)?ii[k][t]:ii[h][t];
        U d=(2*j+1<n)?ii[k+1][t]:ii[h][t];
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
template<int side> __global__ void route(Key key,U firstSlab,U mask,U shift,U span,U ownerBase,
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
            U x=hash_ep<side>(key,i|ownerBase,mask);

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
                    // Pad with copies of a real pair. Both operations are idempotent ORs.
                    U l=x|(off<<24),m=(off>>8)|(x<<16),r=(x>>16)|(off<<8);
                    data[a]=make_uint4(l,m,r,l);
                    data[a+1]=make_uint4(m,r,l,m);
                    data[a+2]=make_uint4(r,l,m,r);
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
template<bool readback>
__device__ __forceinline__ void handle(U x,U i,U top,U base,U *map,U *out) {

    x|=top;
    if constexpr(readback){
        if(map[x>>5]&(1u<<(x&31))){
            i|=base;
            atomicOr(out+(i>>5),1u<<(i&31));
        }
    }else atomicOr(map+(x>>5),1u<<((x&31)^1u));
}

template<bool readback>
__global__ void walk(U start,U shift,U span,const U *counts,const uint4 *data,U cap,U *map,U *out) {
    U slab,p;
    if constexpr(readback){
        slab=start+blockIdx.z*SLABS+blockIdx.y%SLABS;
        p=blockIdx.y/SLABS;
    }else{
        slab=blockIdx.y;p=start+blockIdx.z;
    }
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    U cell=slab*256+p;
    if(q>=min(cap,counts[cell])) return;
    U addr=(cell*cap+q)*3;
    uint4 a=data[addr],b=data[addr+1],c=data[addr+2];
    U top=p<<shift,base=slab*span;
    #define TWO(l,m,r) handle<readback>((l)&0xffffffu,((l)>>24)|(((m)&65535)<<8),top,base,map,out); handle<readback>(((m)>>16)|(((r)&255)<<16),(r)>>8,top,base,map,out)
    TWO(a.x,a.y,a.z);
    TWO(a.w,b.x,b.y);
    TWO(b.z,b.w,c.x);
    TWO(c.y,c.z,c.w);
    #undef TWO
}


#ifndef SPLIT
#define SPLIT 0
#endif
// Index in endpoint-major order for lookups, then ID-major for output. The
// intermediate byte per packet lives in the recycled peer receive buffer.
__global__ void masks(U start,U shift,const U *counts,const uint4 *data,U cap,
                       const U *map,unsigned char *flags) {
    U p=start+blockIdx.z, cell=blockIdx.y*256+p;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell])) return;
    U packet=cell*cap+q,addr=packet*3,top=p<<shift;
    uint4 a=data[addr],b=data[addr+1],c=data[addr+2];
    U mask=0;
    #define TEST(xx,idx) {U x=(xx)|top; mask|=((map[x>>5]>>(x&31))&1u)<<(idx);}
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
struct Local {
    U *counts,*map,*incoming,*live[2],*fail;
    L *total;
    uint4 *data;
    cudaStream_t stream;
    cudaEvent_t tick[5];
};
__global__ void merge(U *map, const U *incoming,U words){
    for(U j=blockIdx.x*blockDim.x+threadIdx.x;j<words;j+=blockDim.x*gridDim.x)
        map[j]|=incoming[j];
}
static void both(Local *g){
    for(int d=0;d<2;++d){
        CU(cudaSetDevice(d));
        CU(cudaStreamSynchronize(g[d].stream));
    }
}
template<int side>
void run(Local *g,Key k,L n,U shift,U cap,float *ms) {
    U span=U(n>>8),ctas=std::min(U(CTAS),std::max(1u,span>>16));
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d]; auto s=a.stream;
        CU(cudaEventRecord(a.tick[0],s));
        CU(cudaMemsetAsync(a.counts,0,32768*4,s));
        CU(cudaMemsetAsync(a.live[side],0,n/16,s));
        CU(cudaMemsetAsync(a.map,0,n/8,s));
        for(U j=0;j<128;j+=16)
            route<side><<<dim3(ctas,16),256,0,s>>>(k,j,U(n-1),shift,span,d?U(n/2):0,a.live[0],a.counts,a.data,cap,a.fail);
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[1],s));
        for(U p=0;p<256;p+=16)
            walk<false><<<dim3((cap+255)/256,128,16),256,0,s>>>(p,shift,span,a.counts,a.data,cap,a.map,a.live[side]);
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[2],s));
    }
    both(g);
    // Neither sender can mutate its local map before both reads finish.
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        CU(cudaMemcpyPeerAsync(g[d].incoming,d,g[1-d].map,1-d,n/8,g[d].stream));
    }
    both(g);
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d]; auto s=a.stream;
        merge<<<1024,256,0,s>>>(a.map,a.incoming,U(n/32));
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[3],s));
        if constexpr(SPLIT){
            auto *flags=reinterpret_cast<unsigned char*>(a.incoming);
            for(U p=0;p<256;p+=16)
                masks<<<dim3((cap+255)/256,128,16),256,0,s>>>(p,shift,a.counts,a.data,cap,a.map,flags);
            CU(cudaGetLastError());
            for(U j=0;j<128;j+=16)
                output_masks<<<dim3((cap+255)/256,256*SLABS,16/SLABS),256,0,s>>>(j,span,a.counts,a.data,cap,flags,a.live[side]);
        }else{
            for(U j=0;j<128;j+=16)
                walk<true><<<dim3((cap+255)/256,256*SLABS,16/SLABS),256,0,s>>>(j,shift,span,a.counts,a.data,cap,a.map,a.live[side]);
        }
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[4],s));
    }
    both(g);
    CU(cudaSetDevice(0));
    for(int j=0;j<4;j++) CU(cudaEventElapsedTime(ms+j,g[0].tick[j],g[0].tick[j+1]));
}
#ifndef PEER_LIBRARY
int main(int argc,char **argv){
    if(argc<6||argc>8){fprintf(stderr,"usage: peer BITS K0 K1 K2 K3 [reps] [outputPrefix]\n");return 1;}
    const L b=number(argv[1]),reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-8),expected=U(n>>19),cap=expected+expected/20+48;
    Local g[2]{};
    int devices=0;
    CU(cudaGetDeviceCount(&devices));
    if(devices<2){fprintf(stderr,"two visible GPUs required\n");return 6;}
    for(int d=0;d<2;d++){
        int allowed=0;
        CU(cudaDeviceCanAccessPeer(&allowed,d,1-d));
        if(!allowed){fprintf(stderr,"peer access unsupported %d->%d\n",d,1-d);return 6;}
    }
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto rc=cudaDeviceEnablePeerAccess(1-d,0);
        if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CU(rc);
        char pci[64]{};
        CU(cudaDeviceGetPCIBusId(pci,sizeof(pci),d));
        fprintf(stderr,"peer device=%d pci=%s bits=%llu cap=%u allocation_bytes=%llu\n",d,pci,b,cap,48ull*32768*cap+2*n/8+std::max(n/8,32768ull*cap)+32768*4+12);
        auto &a=g[d];
        CU(cudaStreamCreateWithFlags(&a.stream,cudaStreamNonBlocking));
        for(auto &e:a.tick) CU(cudaEventCreate(&e));
        a.counts=allocate<U>(32768);
        a.map=allocate<U>(n/32);a.incoming=allocate<U>(std::max(n/32,8192ull*cap));
        a.live[0]=allocate<U>(n/64);a.live[1]=allocate<U>(n/64);
        a.fail=allocate<U>(1);a.total=allocate<L>(1);
        a.data=allocate<uint4>(3ull*32768*cap);
    }
    using Clock=std::chrono::steady_clock;
    for(U r=0;r<reps;r++){
        float ms[8];
        auto start=Clock::now();
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            CU(cudaMemsetAsync(g[d].fail,0,4,g[d].stream));
        }
        run<0>(g,k,n,shift,cap,ms);
        auto mid=Clock::now();
        run<1>(g,k,n,shift,cap,ms+4);
        auto stop=Clock::now();
        L cnt[2]={};
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            U error;
            CU(cudaMemcpy(&error,g[d].fail,4,cudaMemcpyDeviceToHost));
            if(error){fprintf(stderr,"device %d packet overflow\n",d);return 3;}
            for(int side=0;side<2;side++){
                CU(cudaMemset(g[d].total,0,8));
                pop<<<1024,256>>>(g[d].live[side],n/64,g[d].total);
                CU(cudaGetLastError());
                L count;
                CU(cudaMemcpy(&count,g[d].total,8,cudaMemcpyDeviceToHost));
                cnt[side]+=count;
            }
        }
        printf("{\"bits\":%llu,\"rep\":%u,\"split\":%d,\"peer_bytes_each_way\":%llu,\"u_count\":%llu,\"v_count\":%llu,\"route_u_ms\":%.4f,\"map_u_ms\":%.4f,\"exchange_u_ms\":%.4f,\"gather_u_ms\":%.4f,\"route_v_ms\":%.4f,\"map_v_ms\":%.4f,\"exchange_v_ms\":%.4f,\"gather_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",b,r,int(SPLIT),n/4,cnt[0],cnt[1],ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7],std::chrono::duration<double,std::milli>(mid-start).count(),std::chrono::duration<double,std::milli>(stop-start).count());
        fflush(stdout);
    }
    if(argc>7) for(int side=0;side<2;side++){
        char path[4096];int len=snprintf(path,sizeof(path),"%s.%c.bin",argv[7],side?'v':'u');
        if(len<0||len>=int(sizeof(path))) return 5;
        FILE* f=fopen(path,"wb");if(!f){perror(path);return 5;}
        std::vector<U> h(1<<20);
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            for(L j=0;j<n/64;j+=h.size()){
                size_t span=size_t(std::min<L>(n/64-j,h.size()));
                CU(cudaMemcpy(h.data(),g[d].live[side]+j,span*4,cudaMemcpyDeviceToHost));
                if(fwrite(h.data(),4,span,f)!=span) return 5;
            }
        }
        if(fclose(f)) return 5;
    }
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d];
        CU(cudaFree(a.counts));CU(cudaFree(a.map));CU(cudaFree(a.incoming));
        CU(cudaFree(a.live[0]));CU(cudaFree(a.live[1]));CU(cudaFree(a.fail));
        CU(cudaFree(a.total));CU(cudaFree(a.data));
        CU(cudaStreamDestroy(a.stream));
        for(auto e:a.tick) CU(cudaEventDestroy(e));
    }
    return 0;
}
#endif
