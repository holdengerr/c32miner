#pragma once
#ifdef PACK50
static_assert(lb==18 && STRIPE==32);
constexpr U packedStride(L capacity){
    return U(capacity*16/25/buckets/STRIPE)*STRIPE;
}
// Three planes: IDs, 16-bit endpoint lows, then 16 two-bit highs per word.
__device__ __forceinline__ U fragment(const U *src,U pos,U limit){
    U lo=reinterpret_cast<const unsigned short*>(src+limit)[pos];
    U hi=src[limit+limit/2+(pos>>4)]>>((pos&15)*2);
    return lo|((hi&3)<<16);
}
#endif
template<bool wide>
__device__ __forceinline__ uint2 record_at(const U* src,U pos,Key k,U side,U limit){
#ifdef PACK50
    if constexpr(wide)return make_uint2(src[pos],fragment(src,pos,limit));
#else
    if constexpr(wide) return reinterpret_cast<const uint2*>(src)[pos];
#endif
    U i=src[pos];
    return make_uint2(i,ep(k,2ull*i+side,lm));
}
template<bool R,bool W>
__global__ void carry_forward(Key k,U side,const U *src,const U *sizes,U stride,
                              U *dst,U *nextSizes,U nextStride,U *total,U *error){
    __shared__ U map[1u<<(lb-5)];
    const U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        auto item=record_at<R>(src,locate(p,j),k,side,stride*buckets);
        mark(map,item.y);
    }
    __syncthreads();
    U num=0;
    for(U j=t;j<n;j+=blockDim.x){
        auto item=record_at<R>(src,locate(p,j),k,side,stride*buckets);
        if(pair_found(map,item.y)){
            U x=ep(k,2ull*item.x+(side^1u),~0u),next=x>>lb;
            U off=atomicAdd(nextSizes+next,1u);
            if(off<nextStride){
                U pos=locate(next,off);
#ifdef PACK50
                if constexpr(W){
                    U limit=nextStride*buckets;
                    dst[pos]=item.x;
                    reinterpret_cast<unsigned short*>(dst+limit)[pos]=static_cast<unsigned short>(x);
                    U hi=(x&lm)>>16;
                    if(hi)atomicOr(dst+limit+limit/2+(pos>>4),hi<<((pos&15)*2));
                }
#else
                if constexpr(W)reinterpret_cast<uint2*>(dst)[pos]=make_uint2(item.x,x&lm);
#endif
                else dst[pos]=item.x;
            }
            else atomicExch(error,1u);
            num++;
        }
    }
    for(int delta=16;delta;delta/=2)num+=__shfl_down_sync(~0u,num,delta);
    if(!(t&31)&&num)atomicAdd(total,num);
}
