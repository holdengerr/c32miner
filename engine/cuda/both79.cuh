#pragma once
// Keep the current bucket implicit. Each record has a natural ID, a local
// endpoint and the entire opposite endpoint. Alternate those roles on send.
#if BRIDGE35!=3 || !defined(THROUGH35) || defined(FIFO53) || defined(COUNT53) || defined(CACHED36) || defined(EARLY36) || defined(WIDE26)
#error "BOTH79 requires standard local through35"
#endif
static_assert(BOTH79==3 || BOTH79==4);
constexpr int first79=BOTH79==3?4:5;
static_assert(THROUGH35>=first79+2 && THROUGH35<=TAIL_FROM);
template<bool begin,bool last>
__global__ void __launch_bounds__(LOCAL_THREADS) both79(Key k,U side,const U* src,const U* sizes,U stride,
        U* dst,U* nextSizes,U nextStride,U* total,U* error){
    extern __shared__ U map[];
    constexpr U length=1u<<(lb-5);
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
    for(U j=t;j<length;j+=blockDim.x)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        U pos=locate(p,j);
        U low;
        if constexpr(begin || BOTH79==3)low=reinterpret_cast<const uint2*>(src)[pos].y;
        else low=reinterpret_cast<const uint4*>(src)[pos].y;
        mark(map,low);
    }
    __syncthreads();
    U num=0;
    for(U j=t;j<n;j+=blockDim.x){
        U pos=locate(p,j),id,low,other=0;
        if constexpr(begin || BOTH79==3){
            uint2 a=reinterpret_cast<const uint2*>(src)[pos];
            id=a.x;low=a.y;
        }else{
            uint4 a=reinterpret_cast<const uint4*>(src)[pos];
            id=a.x;low=a.y;other=a.z;
        }
        if(!pair_found(map,low))continue;
        if constexpr(begin)other=ep(k,2ull*id+(side^1u),~0u);
        else if constexpr(BOTH79==3)other=src[2*stride*buckets+pos];
        U dest=other>>lb,off=atomicAdd(nextSizes+dest,1u);
        if(off<nextStride){
            U q=locate(dest,off);
            if constexpr(last)dst[q]=id;
            else if constexpr(BOTH79==3){
                reinterpret_cast<uint2*>(dst)[q]=make_uint2(id,other&lm);
                dst[2*nextStride*buckets+q]=(p<<lb)|low;
            }else reinterpret_cast<uint4*>(dst)[q]=make_uint4(id,other&lm,(p<<lb)|low,0);
        }else atomicExch(error,1u);
        ++num;
    }
    for(int d=16;d;d>>=1)num+=__shfl_down_sync(~0u,num,d);
    if(!(t&31)&&num)atomicAdd(total,num);
}
