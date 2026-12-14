#pragma once
// Each warp processes 1024 natural IDs. The immutable V1 bitmap defines a
// stable rank for every set bit. The second pass repeats that same order.
#if !defined(PAIRED) || !defined(FUSED_SEED) || !defined(LOCAL_COUNTS) || !defined(CACHE_FROM) || defined(WIDE26) || defined(C32_PREFIX) || defined(SPLIT_SEED) || defined(CARRY_END)
#error "DIRECT28 requires the standard paired local-count path"
#endif
namespace direct28 {
constexpr U perWarp=1024, warpCount=1u<<22;
constexpr U work=SEED_THREADS;
static_assert(work%32==0 && work<=512);
template<bool forward>
__global__ void pass(Key k,const U* live,U* map,U* dst,U* sizes,U stride,U* count,U* error){
    __shared__ unsigned short packed[work*32];
    U j=blockIdx.x*work+threadIdx.x,lane=threadIdx.x&31;
    U bits=live[j],len=__popc(bits),end=len;
    #pragma unroll
    for(U d=1;d<32;d*=2){
        U prev=__shfl_up_sync(~0u,end,d);
        if(lane>=d)end+=prev;
    }
    U n=__shfl_sync(~0u,end,31),rank=end-len;
    auto offsets=packed+(threadIdx.x>>5)*perWarp;
    while(bits){
        offsets[rank++]=lane*32+__ffs(bits)-1;
        bits&=bits-1;
    }
    __syncwarp();
    U first=(j&~31u)<<5;
#ifdef TAPE28
    U* starts=map+words;
    U* tape=starts+warpCount;
    U base=0;
    if(lane==0){
        if constexpr(forward)base=starts[j>>5];
        else{
            base=atomicAdd(count,n);
            starts[j>>5]=base;
        }
    }
    base=__shfl_sync(~0u,base,0);
    if(base>maxActive || n>maxActive-base){
        if(lane==0)atomicExch(error,1u);
        return;
    }
#endif
    U num=0;
    for(U r=lane;r<n;r+=32){
        U id=first+offsets[r];
        if constexpr(forward){
#ifdef TAPE28
            U x=tape[base+r];
#else
            U x=ep(k,2ull*id,~0u);
#endif
            num+=chfast::send(k,0,id,x,map,dst,sizes,stride,error);
        }else{
            U x=ep(k,2ull*id,~0u);
#ifdef TAPE28
            tape[base+r]=x;
#endif
            mark(map,x);
        }
    }
    if constexpr(forward){
        for(int shift=16;shift;shift>>=1)num+=__shfl_down_sync(~0u,num,shift);
        if(lane==0 && num)atomicAdd(count,num);
    }
}
inline void build(Key k,U* v,U* b,U* counter,U* error){
    CK(cudaMemset(b,0,words*sizeof(U)));
    CK(cudaMemset(counter,0,sizeof(U)));
    pass<false><<<words/work,work>>>(k,v,b,nullptr,nullptr,0,counter,error);
    CK(cudaGetLastError());
}
}
