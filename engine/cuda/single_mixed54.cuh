#pragma once
// Reuse the seed storage once trim 3 has finished. NEXT66 keeps the
// first N records per trim-4 bucket wide, within the existing arena.
#if !defined(PAIRED) || !defined(REPLAY33) || !defined(LOCAL_COUNTS) || !defined(THROUGH35) || BRIDGE35!=3 || defined(WIDE26) || defined(PACK27) || defined(SPLIT_SEED) || defined(SEED_PIPE) || defined(EARLY36) || defined(SHARDS53) || defined(EVEN53) || defined(SEED_PRIVATE) || defined(DIRECT28) || defined(CARRY_END) || defined(XOR27)
#error "MIX54 needs the paired narrow replay path with standard layout"
#endif
namespace mixed54 {
#ifdef LOCAL60
constexpr U bytes60=32768;
static_assert(LOCAL_THREADS==1024 && lb==19);
#else
constexpr U bytes60=0;
#endif
#ifdef PACK60
#ifndef LOCAL60
#error "PACK60 requires LOCAL60"
#endif
constexpr U prefix60=12*LOCAL_THREADS;
#else
constexpr U prefix60=0;
#endif
#ifdef NEXT66
constexpr U second=NEXT66;
#else
constexpr U second=0;
#endif
constexpr U wide=MIX54, outStride=98304;
static_assert(second%LOCAL_THREADS==0 && second%STRIPE==0 && second<=outStride);
constexpr U offset=(outStride+second)*buckets;
static_assert(wide%LOCAL_THREADS==0 && wide%STRIPE==0 && wide<=90112 && buckets==8192);
static_assert(L(REPLAY33)*(scratch/buckets)<=words);
template<U width=wide>
__device__ __forceinline__ void write(U* data,U p,U slot,U id,U low){
    U at=locate(p,slot);
    if(slot<width)reinterpret_cast<uint2*>(data)[at]=make_uint2(id,low);
    else data[width*buckets+at]=id;
}
#ifdef EARLY101
#if defined(LOCAL60) || defined(PACK60) || !defined(HOLD54) || !defined(NEXT66)
#error "EARLY101 needs mixed seed and trim-4 prefixes, HOLD54 and ordinary replay"
#endif
// This path is called before the qualification barrier. Never load the
// bitmap here, even for a successful claim. Only the old atomic word is safe.
template<U side>
__device__ __forceinline__ U known101(Key k,U id,U* dst,U* sizes,U limit,U* error){
    if constexpr(side){
        return chfast::send<3,true>(k,1,id,0,nullptr,dst,sizes,limit,error);
    }else{
        const U full=ep(k,2ull*id+1,~0u),p=full>>lb;
        const U slot=atomicAdd(sizes+p,1u);
        if(slot<limit)write<second>(dst,p,slot,id,full&lm);
        else atomicExch(error,1u);
        return 1;
    }
}
#endif
template<U side>
__device__ __forceinline__ U forward(Key k,U i,U x,const U* map,U* dst,U* sizes,U limit,U* error){
    if constexpr(side==1){
        return chfast::send<3>(k,1,i,x,map,dst,sizes,limit,error);
    }else if constexpr(second==0){
        return chfast::send(k,0,i,x,map,dst,sizes,limit,error);
    }else{
        if(!pair_found(map,x))return 0;
        U full=ep(k,2ull*i+1,~0u),p=full>>lb;
        U j=atomicAdd(sizes+p,1u);
        if(j<limit)write<second>(dst,p,j,i,full&lm);
        else atomicExch(error,1u);
        return 1;
    }
}
// One shared map sees both widths. The replay buffer starts in dead V space.
template<U side>
__global__ void __launch_bounds__(LOCAL_THREADS)
pass(Key k,const U* data,const U* sizes,U stride,U* dst,U* nextSizes,U* total,U* error,U* scratchV){
    constexpr U wide=side?second:MIX54;
    constexpr U limit=side?scratch/2/buckets/STRIPE*STRIPE:outStride;
    extern __shared__ U map[];
    const U t=threadIdx.x;
#ifdef EARLY101
    // Reserve one independent interval per warp. Even if no edge can be
    // forwarded early, one stripe needs at most one ballot and 32 lows.
    constexpr U start101=wide+LOCAL_THREADS*HOLD54;
    constexpr U max101=side?outStride:scratch/buckets;
    static_assert(LOCAL_THREADS==1024 && STRIPE==32 && lb==19 && start101<max101);
    constexpr U rows101=(max101-start101+LOCAL_THREADS-1)/LOCAL_THREADS;
    constexpr U warpWords101=rows101*33;
    static_assert(L(REPLAY33)*(LOCAL_THREADS/32)*warpWords101<=words);
    const U lane=t&31u;
    U* masks101=scratchV+(blockIdx.x*(LOCAL_THREADS/32)+(t>>5))*warpWords101;
    U* tape=masks101+rows101;
#else
    U* tape=scratchV+blockIdx.x*stride;
#endif
    const uint2* pairs=reinterpret_cast<const uint2*>(data);
    const U* ids=data+wide*buckets;
    for(U p=blockIdx.x;p<buckets;p+=gridDim.x){
        U n=sizes[p];
#ifdef EARLY101
        if(n>max101){if(!t)atomicExch(error,1u);continue;}
#endif
        if(n>stride || !n)continue;
        for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
        __syncthreads();
        U split=min(n,wide);
#ifdef HOLD54
        constexpr U skip=LOCAL_THREADS*HOLD54;
        U held[HOLD54],low[HOLD54];
#else
        constexpr U skip=0;
#endif
#if defined(COUNT25) || defined(AUDIT_MAPS)
        if(!t){
            constexpr U capacity=bytes60 ? (prefix60?prefix60:8192) : 0;
            U heldCount=min(n,wide+skip+capacity)-split;
            atomicAdd(total+CHAIN_END,heldCount);
        }
#endif
#ifdef PACK60
        U* cache=map+16384+t;
        #pragma unroll
        for(int q=0;q<4;q++){
            U z[3]={};
            #pragma unroll
            for(int h=0;h<3;h++){
                U j=wide+skip+t+(q*3+h)*LOCAL_THREADS;
                if(j<n){
                    z[h]=ep(k,2ull*ids[locate(p,j)]+side,lm);
                    mark(map,z[h]);
                }
            }
            cache[(2*q)*LOCAL_THREADS]=z[0]|(z[2]<<19);
            cache[(2*q+1)*LOCAL_THREADS]=z[1]|((z[2]>>13)<<19);
        }
#endif
#ifndef EARLY101
        for(U j=wide+skip+prefix60+t;j<n;j+=blockDim.x){
            U id=ids[locate(p,j)];
            U x=ep(k,2ull*id+side,lm);
#if defined(LOCAL60) && !defined(PACK60)
            U q=j-wide-skip;
            if(q<8192)map[16384+q]=x;
            else tape[j]=x;
#else
            tape[j]=x;
#endif
            mark(map,x);
        }
#endif
        #pragma unroll 4
        for(U j=t;j<split;j+=blockDim.x)mark(map,pairs[locate(p,j)].y);
#ifdef HOLD54
        #pragma unroll
        for(int r=0;r<HOLD54;r++){
            U j=wide+t+r*LOCAL_THREADS;
            if(j<n){
                U id=ids[locate(p,j)];
                U x=ep(k,2ull*id+side,lm);
                held[r]=id;low[r]=x;mark(map,x);
            }
        }
#endif
        __syncthreads();
        U num=0;
#ifdef EARLY101
        // All prefix marks are visible. Bits only accumulate, so a pair
        // present at the atomic linearization point is a permanent hit.
        // Keep the loop warp-uniform even in the last incomplete stripe.
        U cursor101=0;
        const U first101=start101+(t&~31u);
        for(U j=first101,row=0;j<n;j+=LOCAL_THREADS,++row){
            const bool valid=j+lane<n;
            U id=0,x=0;
            bool known=false;
            if(valid){
                id=ids[locate(p,j+lane)];
                x=ep(k,2ull*id+side,lm);
                const U old=atomicOr(map+(x>>5),1u<<(x&31));
                known=(old>>((x&31)^1u))&1u;
            }
            const U pending=__ballot_sync(~0u,valid && !known);
            if(!lane)masks101[row]=pending;
            if(known)num+=known101<side>(k,id,dst,nextSizes,limit,error);
            else if(valid)tape[cursor101+__popc(pending&((1u<<lane)-1u))]=x;
            cursor101+=__popc(pending);
        }
        __syncthreads();
#endif
#ifdef HOLD54
        #pragma unroll
        for(int r=0;r<HOLD54;r++){
            U j=wide+t+r*LOCAL_THREADS;
            if(j<n)num+=forward<side>(k,held[r],low[r],map,dst,nextSizes,limit,error);
        }
#endif
        #pragma unroll 4
        for(U j=t;j<split;j+=blockDim.x){
            uint2 x=pairs[locate(p,j)];
            num+=forward<side>(k,x.x,x.y,map,dst,nextSizes,limit,error);
        }
#ifdef PACK60
        #pragma unroll
        for(int h=0;h<12;h++){
            U j=wide+skip+t+h*LOCAL_THREADS;
            if(j<n){
                U a=cache[(h/3*2)*LOCAL_THREADS],c=cache[(h/3*2+1)*LOCAL_THREADS];
                U x=h%3==0?a&lm:h%3==1?c&lm:(a>>19)|((c>>19)<<13);
                num+=forward<side>(k,ids[locate(p,j)],x,map,dst,nextSizes,limit,error);
            }
        }
#endif
#ifdef EARLY101
        cursor101=0;
        for(U j=first101,row=0;j<n;j+=LOCAL_THREADS,++row){
            const U pending=masks101[row];
            if(pending&(1u<<lane)){
                const U value=tape[cursor101+__popc(pending&((1u<<lane)-1u))];
                num+=forward<side>(k,ids[locate(p,j+lane)],value,map,dst,nextSizes,limit,error);
            }
            cursor101+=__popc(pending);
        }
#else
        for(U j=wide+skip+prefix60+t;j<n;j+=blockDim.x){
#if defined(LOCAL60) && !defined(PACK60)
            U q=j-wide-skip;
            U value=q<8192?map[16384+q]:tape[j];
#else
            U value=tape[j];
#endif
            num+=forward<side>(k,ids[locate(p,j)],value,map,dst,nextSizes,limit,error);
        }
#endif
        for(int d=16;d;d/=2)num+=__shfl_down_sync(~0u,num,d);
        if(!(t&31)&&num)atomicAdd(total,num);
        __syncthreads();
    }
}
}
