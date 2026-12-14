#pragma once
// Fused seed emits (natural ID, U low bits). U2 no longer rehashes U.
// Each CTA owns one high prefix, so all parity counterparts are local.
#ifndef SEED26_THREADS
#define SEED26_THREADS 512
#endif
#ifndef UNROLL26
#define UNROLL26 1
#endif
static_assert(SEED26_THREADS%32==0 && SEED26_THREADS<=1024 && SEED26_THREADS>0);
__global__ void qualify26(Key k,const uint2* src,const U* sizes,U stride,
                          U* dst,U* nextSizes,U nextStride,U* total,U* error){
    constexpr int steps26=UNROLL26;
    extern __shared__ U map[];
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || n==0)return;
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    __syncthreads();
#ifdef PACK27
    const U* data=reinterpret_cast<const U*>(src);
    U cuts[7];
    #pragma unroll
    for(int h=0;h<7;h++)cuts[h]=sizes[p+(h+1)*buckets];
    #pragma unroll steps26
    for(U j=t;j<n;j+=blockDim.x)mark(map,record27::low(data,locate(p,j),stride*buckets));
#else
    #pragma unroll steps26
#ifdef REDO54
    for(U j=t;j<n;j+=blockDim.x)mark(map,ep(k,2ull*src[locate(p,j)].x,lm));
#else
    for(U j=t;j<n;j+=blockDim.x)mark(map,src[locate(p,j)].y);
#endif
#endif
    __syncthreads();
    U count=0;
    #pragma unroll steps26
    for(U j=t;j<n;j+=blockDim.x){
#ifdef PACK27
#ifdef LAZY27
        if(!pair_found(map,record27::low(data,locate(p,j),stride*buckets)))continue;
#endif
        uint2 item=record27::get(data,locate(p,j),stride*buckets,j,cuts);
#else
        uint2 item=src[locate(p,j)];
#endif
        count+=chfast::send(k,0,item.x,item.y,map,dst,nextSizes,nextStride,error);
    }
    for(int shift=16;shift;shift>>=1)count+=__shfl_down_sync(~0u,count,shift);
    if(!(t&31)&&count)atomicAdd(total,count);
}
