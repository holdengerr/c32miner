#pragma once
// Include this in place of chain.cuh. Kernel ABI and striped ID layout match.
// CHAIN_WARP_MIN tunes when compaction starts paying for itself. Small
// buckets have little rejection late in the graph and run the direct path.
#ifndef CHAIN_END
#define CHAIN_END 16
#endif
#ifndef CHAIN_WARP_MIN
#define CHAIN_WARP_MIN 4096
#endif
static_assert(CHAIN_END>=4 && !(CHAIN_END&1));
static_assert(CHAIN_WARP_MIN>=0);

namespace chw {
__device__ __forceinline__ void append(Key k,U side,U i,U* dst,U* nextSizes,
                                       U stride,U* error){
    U next=ep(k,2ull*i+(side^1u),~0u)>>lb;
    U off=atomicAdd(nextSizes+next,1u);
    if(off<stride)dst[locate(next,off)]=i;
    else atomicExch(error,1u);
}
}

__global__ void chain_forward(Key k,U side,const U *src,const U *sizes,U stride,
                              U *dst,U *nextSizes,U nextStride,U *total,U *error){
    __shared__ U map[1u<<(lb-5)];
    // Exactly one 32-ID exchange buffer per warp in the standard CTA.
    __shared__ U exchange[256];
    const U p=blockIdx.x,t=threadIdx.x,n=sizes[p],lane=t&31u;
    if(n>stride || !n)return;
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    if(t<256)exchange[t]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        mark(map,ep(k,2ull*i+side,lm));
    }
    __syncthreads();
    U num=0;
    if(n<CHAIN_WARP_MIN || blockDim.x>256){
        for(U j=t;j<n;j+=blockDim.x){
            U i=src[locate(p,j)];
            if(pair_found(map,ep(k,2ull*i+side,lm))){
                chw::append(k,side,i,dst,nextSizes,nextStride,error);
                num++;
            }
        }
        for(int delta=16;delta;delta/=2)num+=__shfl_down_sync(~0u,num,delta);
    }else{
        // Pending IDs occupy lanes [0,pending) in registers. A ballot
        // ranks this stripe's survivors into [pending,pending+live).
        // The interval has at most 32 entries, so wrapping the write into
        // one exchange buffer is injective. A wrapped entry becomes next
        // stripe's register carry, never overwriting the previous carry.
        U pending=0,saved=0;
        U *buf=exchange+(t&~31u);
        for(U j=t;(j&~31u)<n;j+=blockDim.x){
            U i=j<n?src[locate(p,j)]:0;
            bool keep=j<n && pair_found(map,ep(k,2ull*i+side,lm));
            U flags=__ballot_sync(~0u,keep);
            U live=__popc(flags);
            if(keep)buf[(pending+__popc(flags&((1u<<lane)-1)))&31u]=i;
            __syncwarp();
            U incoming=buf[lane];
            __syncwarp();
            U candidate=lane<pending?saved:incoming;
            pending+=live;
            num+=live;
            if(pending>=32){
                chw::append(k,side,candidate,dst,nextSizes,nextStride,error);
                pending-=32;
                saved=incoming;
            }else saved=candidate;
        }
        if(lane<pending)chw::append(k,side,saved,dst,nextSizes,nextStride,error);
    }
    if(!lane && num)atomicAdd(total,num);
}
