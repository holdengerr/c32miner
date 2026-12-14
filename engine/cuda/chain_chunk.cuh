#pragma once
// Include instead of chain.cuh. The shared cache has no persistent layout.
// Default GROUP_BITS=14: 32 KiB map + 7168 * 18 bits = 48,896 bytes.
// CHAIN_CHUNK is an endpoint count per CTA (must be a multiple of 32).
#ifndef CHAIN_END
#define CHAIN_END 16
#endif
#ifndef CHAIN_CHUNK
#define CHAIN_CHUNK 7168
#endif
static_assert(CHAIN_END>=4 && !(CHAIN_END&1));
namespace chchunk {
constexpr U span=CHAIN_CHUNK;
constexpr U mapWords=1u<<(lb-5);
constexpr U planes=lb>16?lb-16:0;
constexpr U highWords=planes?planes*(span/32):1;
static_assert(lb<=18 && span>0 && !(span&31));
static_assert(4*(mapWords+highWords)+2*span<=49152,"CHAIN_CHUNK too large for static shared memory");

__device__ __forceinline__ U emit(Key k,U side,U i,U x,const U* map,
                                  U* dst,U* nextSizes,U nextStride,U* error){
    if(!pair_found(map,x))return 0;
    U next=ep(k,2ull*i+(side^1u),~0u)>>lb;
    U off=atomicAdd(nextSizes+next,1u);
    if(off<nextStride)dst[locate(next,off)]=i;
    else atomicExch(error,1u);
    return 1;
}
}

__global__ void chain_forward(Key k,U side,const U *src,const U *sizes,U stride,
                              U *dst,U *nextSizes,U nextStride,U *total,U *error){
    using namespace chchunk;
    __shared__ U map[mapWords], high[highWords];
    __shared__ unsigned short low[span];
    const U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
    for(U j=t;j<mapWords;j+=blockDim.x)map[j]=0;
    __syncthreads();

    // Replay the excess after qualification. Mark the cached segment last
    // to keep its natural IDs closer to the front of the L2 working set.
    for(U j=t+span;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        mark(map,ep(k,2ull*i+side,lm));
    }
    const U cached=min(n,span),lane=t&31;
    // All 32 lanes enter the ballot, including the last partial stripe.
    for(U j=t;(j&~31u)<cached;j+=blockDim.x){
        U x=0;
        if(j<cached){
            U i=src[locate(p,j)];
            x=ep(k,2ull*i+side,lm);
            mark(map,x);
            low[j]=static_cast<unsigned short>(x);
        }
        #pragma unroll
        for(U b=0;b<planes;b++){
            U word=__ballot_sync(~0u,x&(1u<<(16+b)));
            if(!lane)high[(j>>5)*planes+b]=word;
        }
    }
    __syncthreads();
    U num=0;
    for(U j=t;j<cached;j+=blockDim.x){
        U x=low[j];
        #pragma unroll
        for(U b=0;b<planes;b++){
            U word=high[(j>>5)*planes+b];
            x|=((word>>lane)&1u)<<(16+b);
        }
        U i=src[locate(p,j)];
        num+=emit(k,side,i,x,map,dst,nextSizes,nextStride,error);
    }
    for(U j=t+span;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        U x=ep(k,2ull*i+side,lm);
        num+=emit(k,side,i,x,map,dst,nextSizes,nextStride,error);
    }
    for(int delta=16;delta;delta/=2)num+=__shfl_down_sync(~0u,num,delta);
    if(!lane&&num)atomicAdd(total,num);
}
