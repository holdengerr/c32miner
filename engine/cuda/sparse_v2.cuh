#pragma once
// Sparse V2 ? trade scratch capacity for SipHash replays as active IDs fall.
// Include after hybrid.cu in place of alternate.cuh. Never write beyond b.
// Compile knobs: SP2_STRIPE, SP2_THREADS, SP2_CACHE, SP2_FORMAT (0 adaptive,
// 1 force ID-only, 2 prefer split planes), SP2_FIRST_BITS (14 or 15).
#ifndef SP2_STRIPE
#define SP2_STRIPE 32
#endif
#ifndef SP2_THREADS
#define SP2_THREADS 256
#endif
#ifndef SP2_CACHE
#define SP2_CACHE 8
#endif
#ifndef SP2_FORMAT
#define SP2_FORMAT 0
#endif
#ifndef SP2_FIRST_BITS
#define SP2_FIRST_BITS 15
#endif
namespace sp2 {
#ifndef SP2_SCRATCH
#define SP2_SCRATCH 1360000000u
#endif
constexpr U scratch_words=SP2_SCRATCH;
constexpr U stripe=SP2_STRIPE, threads=SP2_THREADS;
static_assert(threads && threads%32==0 && threads<=1024);
static_assert(stripe>=2 && (stripe&(stripe-1))==0);
static_assert(SP2_FIRST_BITS>=14 && SP2_FIRST_BITS<=15);
enum Mode { ID, SPLIT, WIDE };

template<U bits> __device__ __forceinline__ U pos(U p,U slot){
    return ((slot/stripe)*(1u<<bits)+p)*stripe+(slot%stripe);
}

template<Mode mode,U bits>
__global__ void scatter(Key k,U side,U base,U n,const U* src,U* dest,U* sizes,U stride,U* fail){
    U j=id(base);
    if(j>=n)return;
    U i=src[j],x=ep(k,2ull*i+side,~0u),p=x>>(32-bits);
    U s=atomicAdd(sizes+p,1u);
    if(s>=stride){atomicExch(fail,1u);return;}
    U at=pos<bits>(p,s);
    if constexpr(mode==WIDE){
        reinterpret_cast<uint2*>(dest)[at]=make_uint2(i,x&((1u<<(32-bits))-1u));
    }else{
        dest[at]=i;
        if constexpr(mode==SPLIT){
            reinterpret_cast<unsigned short*>(dest+(stride<<bits))[at]=(unsigned short)x;
        }
    }
}
template<Mode mode,U bits>
__device__ __forceinline__ uint2 fetch(Key k,U side,const U* src,U stride,U p,U j){
    U at=pos<bits>(p,j);
    if constexpr(mode==WIDE)return reinterpret_cast<const uint2*>(src)[at];
    if constexpr(mode==SPLIT)return make_uint2(src[at],reinterpret_cast<const unsigned short*>(src+(stride<<bits))[at]);
    U i=src[at];
    return make_uint2(i,ep(k,2ull*i+side,(1u<<(32-bits))-1));
}
__device__ __forceinline__ void emit(uint2 ix,bool valid,const U* map,U* out,U* count){
    bool keep=valid && pair_found(map,ix.y);
    U flags=__ballot_sync(~0u,keep);
    if(flags){
        U lane=threadIdx.x&31u;
        U start=lane==0?atomicAdd(count,__popc(flags)):0u;
        start=__shfl_sync(~0u,start,0);
        if(keep)out[start+__popc(flags&((1u<<lane)-1u))]=ix.x;
    }
}
// Cache the first few stripes in registers. A long bucket uses a streaming
// continuation, so exactness never relies on a Poisson bucket size estimate.
template<Mode mode,U bits,int cache>
__global__ void reduce(Key k,U side,const U* src,const U* sizes,U stride,U* out,U* count){
    constexpr U map_words=1u<<(27-bits);
    __shared__ U map[map_words];
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n==0 || n>stride)return;
    for(U j=t;j<map_words;j+=threads)map[j]=0;
    __syncthreads();
    uint2 buf[cache?cache:1];
    #pragma unroll
    for(int z=0;z<cache;z++){
        U j=t+z*threads;
        buf[z]=make_uint2(0,0);
        if(j<n){
            buf[z]=fetch<mode,bits>(k,side,src,stride,p,j);
            mark(map,buf[z].y);
        }
    }
    for(U j=t+cache*threads;j<n;j+=threads){
        uint2 ix=fetch<mode,bits>(k,side,src,stride,p,j);
        mark(map,ix.y);
    }
    __syncthreads();
    #pragma unroll
    for(int z=0;z<cache;z++){
        U j=t+z*threads;
        if((j&~31u)<n)emit(buf[z],j<n,map,out,count);
    }
    for(U j=t+cache*threads;(j&~31u)<n;j+=threads){
        uint2 ix=j<n?fetch<mode,bits>(k,side,src,stride,p,j):make_uint2(0,0);
        emit(ix,j<n,map,out,count);
    }
}
template<U bits> inline U stride_for(U n){
    double mu=double(n)/(1u<<bits);
    return (U(mu+10*std::sqrt(mu)+64)+stripe-1)/stripe*stripe;
}
template<Mode mode,U bits,int cache>
inline void run(Key k,U side,U n,U* a,U* b,U* count,U* overflowed,U* sizes){
    constexpr U fan=1u<<bits;
    constexpr U maxstride=U((2ull*scratch_words)/(mode==WIDE?4:(mode==SPLIT?3:2))/fan/stripe)*stripe;
    static_assert(maxstride>0);
    U stride=std::min(maxstride,stride_for<bits>(n));
    CK(cudaMemset(sizes,0,fan*sizeof(U)));
    constexpr U chunk=1u<<26;
    for(U base=0;base<n;base+=chunk){
        U blocks=(std::min(chunk,n-base)+255)/256;
        scatter<mode,bits><<<blocks,256>>>(k,side,base,n,a,b,sizes,stride,overflowed);
    }
    CK(cudaGetLastError());
    if constexpr(cache>0){
        if(n<=2ull*cache*threads*fan){
            reduce<mode,bits,cache><<<fan,threads>>>(k,side,b,sizes,stride,a,count);
            CK(cudaGetLastError());
            return;
        }
    }
    reduce<mode,bits,0><<<fan,threads>>>(k,side,b,sizes,stride,a,count);
    CK(cudaGetLastError());
}
}
inline void alternate(Key k,U side,U n,U* a,U* b,U* count,U* overflowed,U* sizes){
    if(!n)return;
    const L slots=L(sp2::stride_for<16>(n))<<16;
    if(SP2_FORMAT==0 && slots*2<=sp2::scratch_words)
        sp2::run<sp2::WIDE,16,SP2_CACHE>(k,side,n,a,b,count,overflowed,sizes);
    else if(SP2_FORMAT!=1 && slots*3<=2ull*sp2::scratch_words)
        sp2::run<sp2::SPLIT,16,SP2_CACHE>(k,side,n,a,b,count,overflowed,sizes);
    else
        sp2::run<sp2::ID,SP2_FIRST_BITS,SP2_CACHE>(k,side,n,a,b,count,overflowed,sizes);
}
