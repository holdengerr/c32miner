#define main uv_benchmark
#include "uv.cu"
#undef main
#include <chrono>
#include <vector>
#ifdef USE_REPLAY
#include <cerrno>
#include <cstdlib>
#define STAGE_LIBRARY
namespace tiled {
#ifdef USE_ORDERED
#define ORDERED_LIBRARY
#ifdef CACHE_STAGE
#define CACHE_LIBRARY
#include "../packed/band_cache.cu"
#elif defined(BAND_STAGE)
#define BAND_LIBRARY
#include "../packed/once_split.cu"
#elif defined(COMPACT_ROUTE)
#include "../packed/compact.cu"
#elif defined(SPLIT_GATHER)
#include "../packed/split.cu"
#else
#include "../packed/ordered.cu"
#endif
#else
#include "../packed/stage.cu"
#define STAGE_PASSES 1
#endif
}
#endif

__global__ void unpack(const U* v,U words,U* out,U* counter){
    U j=id(0), lane=threadIdx.x%32;
    U bits=j<words?v[j]:0;
    U len=__popc(bits), end=len;
    for(int step=1;step<32;step*=2){
        U x=__shfl_up_sync(~0u,end,step);
        if(lane>=step) end+=x;
    }
    U start=lane==31 && end?atomicAdd(counter,end):0u;
    U pos=__shfl_sync(~0u,start,31)+end-len;
    while(bits){
        out[pos++]=32*j+(__ffs(bits)-1);
        bits&=bits-1;
    }
}
__global__ void collect(Key k,U mask,U side,U base,U limit,const U* ids,U* presence){
    U j=id(base);
    if(j<limit)mark(presence,ep(k,2ull*ids[j]+side,mask));
}
__global__ void select_ids(Key k,U mask,U side,U base,U limit,const U* ids,const U* presence,U* out,U* counter){
    U j=id(base), lane=threadIdx.x%32;
    U i=j<limit?ids[j]:0;
    bool keep=j<limit && pair_found(presence,ep(k,2ull*i+side,mask));
    U flags=__ballot_sync(~0u,keep);
    if(!flags)return;
    U start=lane==0?atomicAdd(counter,__popc(flags)):0;
    start=__shfl_sync(~0u,start,0);
    if(keep)out[start+__popc(flags&((1u<<lane)-1))]=i;
}
#include <cmath>
#ifndef GROUP_BITS
#define GROUP_BITS 14
#endif
#ifndef STRIPE
#define STRIPE 32
#endif
constexpr U buckets=1u<<GROUP_BITS, lb=32-GROUP_BITS, lm=(1u<<lb)-1;
#if GROUP_BITS==13
#if !(defined(PAIRED) || (defined(ROUTE_V1) && defined(USE_CHAIN))) || defined(CHAIN_CHUNK) || defined(CARRY_END) || defined(CHAIN_WARP)
#error "64 KiB map requires paired or routed plain or cached chain"
#endif
constexpr U localBytes=65536;
#else
static_assert(GROUP_BITS>=14 && GROUP_BITS<=20);
constexpr U localBytes=0;
#endif
#ifndef LOCAL_THREADS
#define LOCAL_THREADS 256
#endif
static_assert(LOCAL_THREADS%32==0 && LOCAL_THREADS>=32 && LOCAL_THREADS<=1024);
__device__ __forceinline__ U locate(U p,U s){
#ifdef XOR27
    // Remap prefixes independently in each row. This permutation has
    // no effect on stripe capacity or the lane within the stripe.
    static_assert(XOR27>=0 && XOR27<GROUP_BITS);
    p^=((s/STRIPE)<<XOR27)&(buckets-1);
#endif
    return ((s/STRIPE)*buckets+p)*STRIPE+s%STRIPE;
}
__global__ void route(Key k,U side,U base,U n,const U* in,U* stage,U* sizes,U stride,U* error){
    U j=id(base);
    if(j>=n)return;
    U i=in[j], p=ep(k,2ull*i+side,~0u)>>lb;
    U s=atomicAdd(sizes+p,1);
    if(s<stride)stage[locate(p,s)]=i;
    else atomicExch(error,1u);
}
__global__ void filter_local(Key k,U side,const U* stage,const U* sizes,U stride,U* out,U* total){
#if GROUP_BITS==13
    extern __shared__ U map[];
#else
    __shared__ U map[1u<<(lb-5)];
#endif
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride||!n)return;
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        U i=stage[locate(p,j)];
        mark(map,ep(k,2ull*i+side,lm));
    }
    __syncthreads();
    U lane=t%32;
    for(U j=t;j<((n+31)&~31u);j+=blockDim.x){
        U i=j<n?stage[locate(p,j)]:0;
        bool keep=j<n && pair_found(map,ep(k,2ull*i+side,lm));
        U flags=__ballot_sync(~0u,keep);
        if(flags){
            U s=lane==0?atomicAdd(total,__popc(flags)):0;
            s=__shfl_sync(~0u,s,0);
            if(keep)out[s+__popc(flags&((1u<<lane)-1))]=i;
        }
    }
}

struct Record {U i,u,v;};
static_assert(sizeof(Record)==12);
__global__ void materialize(Key k,U mask,U n,const U* ids,Record* out){
    U j=id(0);
    if(j<n){
        U i=ids[j];
        out[j]={i,ep(k,2ull*i,mask),ep(k,2ull*i+1,mask)};
    }
}
#ifndef HYBRID_LIBRARY
int main(int argc,char**argv) try{
    if(argc!=8)throw std::runtime_error("solve bits K0 K1 K2 K3 half_rounds output");
    int bits=parse(argv[1],10,8,32);
    Key k{parse(argv[2],16,0,~0ull),parse(argv[3],16,0,~0ull),parse(argv[4],16,0,~0ull),parse(argv[5],16,0,~0ull)};
    if(bits!=32)throw std::runtime_error("requires 32 bits");
    int rounds=parse(argv[6],10,2,10000);
    L edges=1ull<<bits, chunk=std::min(edges,1ull<<26);
    U mask=edges-1, words=edges/32;
    size_t bytes=words*4ull;
    U *up,*u,*v,*count,*a,*b;
    Stats* d;
    auto t0=std::chrono::steady_clock::now();
    CK(cudaMalloc(&up,bytes));
    CK(cudaMalloc(&u,bytes)); CK(cudaMalloc(&v,bytes));
    CK(cudaMalloc(&count,4)); CK(cudaMalloc(&d,sizeof(Stats)));
#ifdef USE_REPLAY
    if(bits<16)throw std::runtime_error("replay needs >=16 bits");
    const U cap=U((edges>>12)*CAP_PCT/100/STAGE_PASSES+16);
    auto slots=tiled::allocate<U>(4096);
    auto data=tiled::allocate<uint4>(3ull*cap*256);
    cudaEvent_t ev[6];
    for(auto& e:ev)CK(cudaEventCreate(&e));
    tiled::Key key{k.a,k.b,k.c,k.d};
    tiled::process<0>(key,edges,bits-8,cap,nullptr,slots,data,up,u,ev);
    tiled::process<1>(key,edges,bits-8,cap,u,slots,data,up,v,ev+3);
    CK(cudaEventSynchronize(ev[5]));
    for(auto e:ev)CK(cudaEventDestroy(e));
    CK(cudaFree(data)); CK(cudaFree(slots));
#else
    U *vp, blocks=chunk/256;
    CK(cudaMalloc(&vp,bytes));
    CK(cudaMemset(up,0,bytes)); CK(cudaMemset(vp,0,bytes));
    for(L j=0;j<edges;j+=chunk)mark_u<<<blocks,256>>>(k,U(j),mask,up);
    for(L j=0;j<edges;j+=chunk)u_to_v<<<blocks,256>>>(k,U(j),mask,up,u,vp);
    for(L j=0;j<edges;j+=chunk)trim_v<<<blocks,256>>>(k,U(j),mask,vp,u,v);
    CK(cudaGetLastError());
    CK(cudaFree(vp));
#endif
#ifdef USE_REPLAY
    auto count_live=[&](U* map) {
        CK(cudaMemset(d,0,sizeof(Stats)));
        tiled::pop<<<1024,256>>>(map,words,&d->count);
        Stats s;
        CK(cudaMemcpy(&s,d,sizeof(s),cudaMemcpyDeviceToHost));
        return s;
    };
    Stats us=count_live(u), vs=count_live(v);
#else
    Stats us=summarize(u,words,d), vs=summarize(v,words,d);
#endif
    CK(cudaFree(u));
    if(vs.count>=0xf0000000ull)throw std::runtime_error("survivor capacity exceeded");
    U n=vs.count;
    std::vector<U> counts={U(us.count),n};
    auto report=[&](){
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        printf(R"({"round":%zu,"count":%u,"elapsed":%.6f})" "\n",counts.size(),n,sec); fflush(stdout);
    };
    report();
    size_t capacity=4ull*std::max(1u,n);
    double mu=double(n)/buckets;
    U stride=(U(mu+10*std::sqrt(mu)+64)+STRIPE-1)/STRIPE*STRIPE;
    size_t slotsTotal=size_t(stride)*buckets;
    if(slotsTotal>=0xffffffffull)throw std::runtime_error("stage capacity");
    U *sizes,*overflowed;
    CK(cudaMalloc(&sizes,4*buckets)); CK(cudaMalloc(&overflowed,4));
    CK(cudaMalloc(&a,capacity)); CK(cudaMalloc(&b,4*slotsTotal));
    CK(cudaMemset(count,0,4));
    unpack<<<(words+255)/256,256>>>(v,words,a,count);
    CK(cudaGetLastError()); CK(cudaMemcpy(&n,count,4,cudaMemcpyDeviceToHost));
    if(n!=vs.count)throw std::runtime_error("unpack mismatch");
    CK(cudaFree(v));
    for(int r=2;r<rounds && n;r++){
        CK(cudaMemset(count,0,4)); CK(cudaMemset(sizes,0,4*buckets)); CK(cudaMemset(overflowed,0,4));
        for(L j=0;j<n;j+=chunk)route<<<(std::min<L>(chunk,n-j)+255)/256,256>>>(k,r&1,U(j),n,a,b,sizes,stride,overflowed);
        filter_local<<<buckets,256>>>(k,r&1,b,sizes,stride,a,count);
        CK(cudaGetLastError()); CK(cudaMemcpy(&n,count,4,cudaMemcpyDeviceToHost));
        U over;CK(cudaMemcpy(&over,overflowed,4,cudaMemcpyDeviceToHost));
        if(over)throw std::runtime_error("routed bucket overflow");
        counts.push_back(n); report();
    }
    CK(cudaFree(up)); CK(cudaFree(b));
    FILE* f=fopen(argv[7],"wb");
    if(!f)throw std::runtime_error("open failed");
    if(n){
        U block=std::min(n,1u<<20);
        Record* dst;
        CK(cudaMalloc(&dst,12ull*block));
        std::vector<Record> host(block);
        for(U offset=0;offset<n;offset+=block){
            U m=std::min(block,n-offset);
            materialize<<<(m+255)/256,256>>>(k,mask,m,a+offset,dst);
            CK(cudaGetLastError()); CK(cudaMemcpy(host.data(),dst,12ull*m,cudaMemcpyDeviceToHost));
            if(fwrite(host.data(),12,m,f)!=m)throw std::runtime_error("write failed");
        }
        CK(cudaFree(dst));
    }
    if(fclose(f))throw std::runtime_error("close failed");
    printf(R"({"counts":[%llu)",us.count);
    for(size_t i=1;i<counts.size();i++)printf(",%u",counts[i]);
    puts("]}");
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
#endif
