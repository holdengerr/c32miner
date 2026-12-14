#pragma once
// Continue directly from one partitioned stage to the next. While active,
// the counters record survivor populations without a host round trip.
#ifndef CHAIN_END
#define CHAIN_END 16
#endif
static_assert(CHAIN_END>=4 && !(CHAIN_END&1));
// Input holds natural IDs routed by current endpoint. Every survivor is
// appended exactly once into the next side's partition in the other arena.
__global__ void chain_forward(Key k,U side,const U *src,const U *sizes,U stride,
                              U *dst,U *nextSizes,U nextStride,U *total,U *error){
#if GROUP_BITS==13
    extern __shared__ U map[];
#else
    __shared__ U map[1u<<(lb-5)];
#endif
    const U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        mark(map,ep(k,2ull*i+side,lm));
    }
    __syncthreads();
    U num=0;
    for(U j=t;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        if(pair_found(map,ep(k,2ull*i+side,lm))){
            U next=ep(k,2ull*i+(side^1u),~0u)>>lb;
            U off=atomicAdd(nextSizes+next,1u);
            if(off<nextStride)dst[locate(next,off)]=i;
            else atomicExch(error,1u);
            num++;
        }
    }
    for(int delta=16;delta;delta/=2)num+=__shfl_down_sync(~0u,num,delta);
    if(!(t&31)&&num)atomicAdd(total,num);
}
