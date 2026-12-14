#pragma once
#if (defined(ALL48) || defined(DEEP48) || defined(EARLY48)) && !defined(QUEUE44)
#error "Queue extensions require QUEUE44"
#endif
#if defined(WINDOW48) && !defined(REPLAY33)
#error "Windowed replay requires REPLAY33"
#endif
#if defined(EARLY48) && (!defined(EXTRA_PACK) || defined(DEEP48) || CACHE_EXTRA!=12)
#error "Mixed early cache requires packed 12-entry base and two queue pages"
#endif
// Include instead of chain.cuh after hybrid.cu. ABI and output layout match.
// CHAIN_CACHE = records per thread. 0 is an uncached control. With
// CHAIN_CACHE_IDS=0 only the low endpoint bits persist through the barrier.
// Every record beyond the register window follows the exact replay path.
#ifndef CHAIN_END
#define CHAIN_END 16
#endif
#ifndef CHAIN_CACHE
#define CHAIN_CACHE 4
#endif
#ifndef CHAIN_CACHE_IDS
#define CHAIN_CACHE_IDS 1
#endif
static_assert(CHAIN_END>=4 && !(CHAIN_END&1));
static_assert(CHAIN_CACHE>=0 && CHAIN_CACHE<=32);
static_assert(CHAIN_CACHE_IDS==0 || CHAIN_CACHE_IDS==1);
#ifndef CACHE_EXTRA
#define CACHE_EXTRA 0
#endif
#if CACHE_EXTRA
#if defined(EXTRA_PACK) && defined(EXTRA_IDS)
#error "Choose packed endpoints or paired IDs"
#endif
#if !defined(CACHE_FROM) || GROUP_BITS!=13
#error "Extended cache needs the adaptive 64 KiB map"
#endif
// The first 64 KiB hold the presence bits. Optionally store three
// 19-bit endpoints per pair of words, with the third split 13 + 6.
#ifdef EXTRA_PACK
static_assert(CACHE_EXTRA%3==0);
constexpr int extraWords=CACHE_EXTRA/3*2;
#elif defined(EXTRA_IDS)
constexpr int extraWords=CACHE_EXTRA*2;
#else
constexpr int extraWords=CACHE_EXTRA;
#endif
static_assert(CACHE_EXTRA>0 && extraWords*LOCAL_THREADS<=8192);
constexpr U extraBytes=extraWords*LOCAL_THREADS*sizeof(U);
#else
constexpr U extraBytes=0;
#endif

namespace chfast {
#ifdef QUEUE44
#if defined(REPLAY33) || !defined(CACHE_FROM) || GROUP_BITS!=13
#error "QUEUE44 requires the narrow 13-bit cached path"
#endif
// Only survivors reach this point. No map probes or endpoint copies remain.
__device__ __forceinline__ void queued_send(Key k,U side,U i,U* dst,U* sizes,U stride,U* error){
    U next=ep(k,2ull*i+(side^1u),~0u)>>lb;
    U off=atomicAdd(sizes+next,1u);
    if(off<stride)dst[locate(next,off)]=i;
    else atomicExch(error,1u);
}
#endif

#ifdef COUNT53
#if !defined(PAIRED) || !defined(REPLAY33) || !defined(THROUGH35) || defined(CARRY_END) || defined(WIDE26)
#error "COUNT53 requires the paired replay chain"
#endif
// Read each destination size once after the producer has finished.
__global__ void sum53(const U *sizes,U *total){
    U i=threadIdx.x+blockIdx.x*blockDim.x;
    U n=i<buckets?sizes[i]:0;
    for(int d=16;d;d/=2)n+=__shfl_down_sync(~0u,n,d);
    if(!(i&31))atomicAdd(total,n);
}
#endif
#ifdef FIFO53
#if !defined(THROUGH35) || defined(CACHED36) || BRIDGE35!=3
#error "FIFO53 needs wide local consumers without register caching"
#endif
constexpr U fifoBytes53=LOCAL_THREADS*2*sizeof(U);
#else
constexpr U fifoBytes53=0;
#endif
template<int mode=0,bool qualified=false>
__device__ __forceinline__ U send(Key k,U side,U i,U x,const U* map,
                                  U* dst,U* nextSizes,U nextStride,U* error,U* future=nullptr){
    if constexpr(!qualified){if(!pair_found(map,x))return 0;}
    U full=ep(k,2ull*i+(side^1u),~0u),next=full>>lb;
    if constexpr(mode==1 || mode==2)mark(future,full);
    U off=atomicAdd(nextSizes+next,1u);
    if(off<nextStride){
        if constexpr(mode>=2)reinterpret_cast<uint2*>(dst)[locate(next,off)]=make_uint2(i,full&lm);
        else dst[locate(next,off)]=i;
    }
    else atomicExch(error,1u);
    return 1;
}
}

#ifdef CACHE_FROM
template<int slots,int extra=(slots==CHAIN_CACHE ? CACHE_EXTRA : 0)
#ifdef REPLAY33
    ,bool buffered=false,int mode=0
#endif
    >
#endif
#if GROUP_BITS==13
__global__ void __launch_bounds__(LOCAL_THREADS)
#else
__global__ void
#endif
chain_forward(Key k,U side,const U *src,const U *sizes,U stride,
                              U *dst,U *nextSizes,U nextStride,U *total,U *error
#ifdef REPLAY33
                              ,U *workspace=nullptr
#endif
                              ){
#ifndef CACHE_FROM
    constexpr int slots=CHAIN_CACHE;
    constexpr int extra=0;
#endif
#if GROUP_BITS==13
    extern __shared__ U map[];
#else
    __shared__ U map[1u<<(lb-5)];
#endif
#ifdef REPLAY33
    const U t=threadIdx.x;
    // Each CTA owns one stride of temporary storage across all its buckets.
#ifdef WINDOW48
#if defined(GROUP34) || defined(BRIDGE35) || defined(WORDCOUNT34) || !defined(ROUTE_V1)
#error "Windowed replay requires simple narrow RTX replay"
#endif
    // A fixed number of CTA stripes shares the consumed bitmap space.
    // Slots outside the window use exact recomputation.
    constexpr U capacity48=WINDOW48*LOCAL_THREADS;
    static_assert(WINDOW48>0 && 1ull*WINDOW48*LOCAL_THREADS*REPLAY33<=(1ull<<27));
    U *tape=buffered ? workspace+blockIdx.x*capacity48 : nullptr;
#else
    U *tape=buffered ? workspace+blockIdx.x*stride : nullptr;
#endif
    for(U p=blockIdx.x;p<(buffered?buckets:gridDim.x);p+=gridDim.x){
    const U n=sizes[p];
    if(n>stride || !n)continue;
#else
    const U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
#endif
#if defined(CACHE_FROM) && (defined(AUDIT_MAPS) || defined(COUNT25))
    // Audit only. The second plane mirrors the per-pass total indices.
    if(!t)atomicAdd(total+CHAIN_END,min(n,U(slots+extra)*blockDim.x));
#endif
    for(U j=t;j<(1u<<(lb-5));j+=blockDim.x)map[j]=0;
    __syncthreads();
#ifdef WORDCOUNT34
#if !defined(REPLAY33) || !defined(COUNT25)
#error "WORDCOUNT34 requires counted replay"
#endif
    if constexpr(buffered){
        if(!t){
            U remaining=n-min(n,U(slots+extra)*blockDim.x);
#ifdef GROUP34
            U span=GROUP34*blockDim.x;
            U stored=WORDS34*((remaining/span)*blockDim.x+min(remaining%span,blockDim.x));
#else
            U stored=remaining;
#endif
            atomicAdd(total+2*CHAIN_END,stored);
        }
    }
#endif
    auto forward=[&](U i,U x){
#ifdef REPLAY33
        return chfast::send<mode>(k,side,i,x,map,dst,nextSizes,nextStride,error,
                                   mode?workspace+gridDim.x*stride:nullptr);
#else
        return chfast::send(k,side,i,x,map,dst,nextSizes,nextStride,error);
#endif
    };
    // Stream the long tail first. No cached values occupy registers yet.
    const U tail=t+(slots+extra)*blockDim.x;
#ifdef GROUP34
    // Each lane packs a stripe group independently. Even a partial group
    // fits because the tape starts at index zero, below the register window.
    static_assert(lb==19 && REG33>=GROUP34 && (GROUP34==3 || GROUP34==5));
    static_assert(WORDS34==GROUP34 || WORDS34==(GROUP34==3?2:3));
    if constexpr(buffered){
        for(U j=tail,w=t;j<n;j+=GROUP34*blockDim.x,w+=WORDS34*blockDim.x){
            U x[GROUP34]={};
            #pragma unroll
            for(U h=0;h<GROUP34;h++){
                U pos=j+h*blockDim.x;
                if(pos<n){
                    x[h]=ep(k,2ull*src[locate(p,pos)]+side,lm);
                    mark(map,x[h]);
                }
            }
#if WORDS34==GROUP34
            #pragma unroll
            for(U h=0;h<GROUP34;h++)tape[w+h*blockDim.x]=x[h];
#elif GROUP34==3
            tape[w]=x[0]|(x[2]<<19);
            tape[w+blockDim.x]=x[1]|((x[2]>>13)<<19);
#else
            tape[w]=x[0]|(x[1]<<19);
            tape[w+blockDim.x]=(x[1]>>13)|(x[2]<<6)|(x[3]<<25);
            tape[w+2*blockDim.x]=(x[3]>>7)|(x[4]<<12);
#endif
        }
    }else{
#endif
    for(U j=tail;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
        U x=ep(k,2ull*i+side,lm);
#ifdef REPLAY33
#ifdef WINDOW48
        if constexpr(buffered){
            U pos=j-(slots+extra)*blockDim.x;
            if(pos<capacity48)tape[pos]=x;
        }
#else
        if constexpr(buffered)tape[j]=x;
#endif
#endif
        mark(map,x);
    }
#ifdef GROUP34
    }
#endif
#if CACHE_EXTRA
    U* more=map+(1u<<(lb-5))+t;
    if constexpr(extra){
#ifdef EXTRA_PACK
        #pragma unroll
        for(int q=0;q<extra/3;q++){
            U x[3]={};
            #pragma unroll
            for(int h=0;h<3;h++){
                U j=t+(slots+q*3+h)*blockDim.x;
                if(j<n){
                    U i=src[locate(p,j)];
                    x[h]=ep(k,2ull*i+side,lm);
                    mark(map,x[h]);
                }
            }
            more[2*q*blockDim.x]=x[0]|(x[2]<<19);
            more[(2*q+1)*blockDim.x]=x[1]|((x[2]>>13)<<19);
        }
#else
        #pragma unroll
        for(int h=0;h<extra;h++){
            U j=t+(slots+h)*blockDim.x;
            if(j<n){
                U i=src[locate(p,j)],x=ep(k,2ull*i+side,lm);
                more[h*blockDim.x]=x;
#ifdef EXTRA_IDS
                more[(extra+h)*blockDim.x]=i;
#endif
                mark(map,x);
            }
        }
#endif
    }
#endif
#if CHAIN_CACHE > 0
    U low[slots];
#if CHAIN_CACHE_IDS
    U ids[slots];
#endif
    // Static indexing lets each slot scalarize. For partially filled
    // stripes the same predicate guards both store and later use.
    #pragma unroll
    for(int r=0;r<slots;r++){
        U j=t+r*blockDim.x;
        if(j<n){
            U i=src[locate(p,j)];
            U x=ep(k,2ull*i+side,lm);
            low[r]=x;
#if CHAIN_CACHE_IDS
            ids[r]=i;
#endif
            mark(map,x);
        }
    }
#endif
    __syncthreads();
    U num=0;
#ifdef QUEUE44
#ifdef EARLY48
    constexpr bool staged48=(extra==0 || extra==EARLY48) && slots==CHAIN_CACHE;
#else
    constexpr bool staged48=extra==0 && slots==CHAIN_CACHE;
#endif
#endif
#if CHAIN_CACHE > 0
#ifdef ALL48
    static_assert(CHAIN_CACHE_IDS && CHAIN_CACHE>0);
    if constexpr(!staged48){
#endif
    #pragma unroll
    for(int r=0;r<slots;r++){
        U j=t+r*blockDim.x;
        if(j<n){
#if CHAIN_CACHE_IDS
            U i=ids[r];
#else
            U i=src[locate(p,j)];
#endif
            num+=forward(i,low[r]);
        }
    }
#ifdef ALL48
    }
#endif
#endif
#if CACHE_EXTRA
    if constexpr(extra){
        #pragma unroll
        for(int h=0;h<extra;h++){
            U j=t+(slots+h)*blockDim.x;
            if(j<n){
#ifdef EXTRA_PACK
                U first=more[(h/3*2)*blockDim.x],second=more[(h/3*2+1)*blockDim.x];
                U x=h%3==0 ? first&lm : h%3==1 ? second&lm : (first>>19)|((second>>19)<<13);
#else
                U x=more[h*blockDim.x];
#endif
#ifdef EXTRA_IDS
                U i=more[(extra+h)*blockDim.x];
#else
                U i=src[locate(p,j)];
#endif
                num+=forward(i,x);
            }
        }
    }
#endif
#ifdef GROUP34
    if constexpr(buffered){
        for(U j=tail,w=t;j<n;j+=GROUP34*blockDim.x,w+=WORDS34*blockDim.x){
#if WORDS34==GROUP34
            U x[GROUP34];
            #pragma unroll
            for(U h=0;h<GROUP34;h++)x[h]=tape[w+h*blockDim.x];
#else
            U l=tape[w],r=tape[w+blockDim.x];
#if GROUP34==3
            U x[3]={l&lm,r&lm,(l>>19)|((r>>19)<<13)};
#else
            U z=tape[w+2*blockDim.x];
            U x[5]={l&lm,((l>>19)|(r<<13))&lm,(r>>6)&lm,((r>>25)|(z<<7))&lm,z>>12};
#endif
#endif
            #pragma unroll
            for(U h=0;h<GROUP34;h++){
                U pos=j+h*blockDim.x;
                if(pos<n)num+=forward(src[locate(p,pos)],x[h]);
            }
        }
    }else{
#endif
#ifdef QUEUE44
    // Extra shared cache is disabled on trims 3 and 4. Reuse that
    // capacity as a warp-local FIFO on long buckets only.
    if constexpr(staged48){
#ifdef DEEP48
        // Four pages leave the last drained page untouched until after
        // the next warp barrier. A batch can cover at most two pages.
        constexpr U pages=4;
#else
        constexpr U pages=2;
#endif
        __shared__ U staging44[pages*LOCAL_THREADS];
        U lane=t&31;
        U *items=staging44+pages*(t-lane);
        U pending=0,head=0;
        auto enqueue=[&](bool take,U i){
            num+=U(take);
            U mask=__ballot_sync(~0u,take);
            if(take)items[(head+pending+__popc(mask&((1u<<lane)-1)))&(pages*32-1)]=i;
            pending+=__popc(mask);
            __syncwarp();
            if(pending>=32){
                U value=items[head+lane];
                chfast::queued_send(k,side,value,dst,nextSizes,nextStride,error);
                pending-=32;
                head=(head+32)&(pages*32-1);
            }
#ifndef DEEP48
            __syncwarp();
#endif
        };
#ifdef ALL48
        #pragma unroll
        for(int r=0;r<slots;r++){
            bool valid=t+r*blockDim.x<n;
            bool take=valid && pair_found(map,low[r]);
            enqueue(take,valid?ids[r]:0u);
        }
#endif
        for(U j=tail;(j&~31u)<n;j+=blockDim.x){
            bool take=false;
            U i=0;
            if(j<n){
                i=src[locate(p,j)];
                take=pair_found(map,ep(k,2ull*i+side,lm));
            }
            enqueue(take,i);
        }
        if(lane<pending){
            chfast::queued_send(k,side,items[head+lane],dst,nextSizes,nextStride,error);
        }
    }else{
#endif
    for(U j=tail;j<n;j+=blockDim.x){
        U i=src[locate(p,j)];
#ifdef REPLAY33
#ifdef WINDOW48
        U pos=j-(slots+extra)*blockDim.x;
        U x=buffered && pos<capacity48?tape[pos]:ep(k,2ull*i+side,lm);
#else
        U x=buffered?tape[j]:ep(k,2ull*i+side,lm);
#endif
#else
        U x=ep(k,2ull*i+side,lm);
#endif
        num+=forward(i,x);
    }
#if defined(QUEUE44) || defined(GROUP34)
    }
#endif
#ifndef COUNT53
    // Keep braces around the fallback loop above. The reduction must
    // apply to both branches (regression header 5637, CUDA 13.3).
#if defined(QUEUE44) || defined(REDUCE44)
    num=__reduce_add_sync(~0u,num);
#else
    for(int delta=16;delta;delta/=2)num+=__shfl_down_sync(~0u,num,delta);
#endif
    if(!(t&31)&&num)atomicAdd(total,num);
#endif
#ifdef REPLAY33
    // All map readers and tape readers must finish before either is reused.
    if constexpr(buffered)__syncthreads();
    }
#endif
}

#ifdef BRIDGE35
// Trim 5 consumes U. Extended chains alternate sides. Modes 1 and 2 load a prebuilt presence plane.
// Mode 3 builds that plane locally. Only mode 1 recomputes the endpoint.
static_assert(BRIDGE35>=1 && BRIDGE35<=3 && lb==19);
#ifdef THROUGH35
static_assert(BRIDGE35==3 && THROUGH35>=6 && THROUGH35<=28);
template<bool wide>
#endif
__global__ void __launch_bounds__(LOCAL_THREADS)
consume35(Key k,const U *src,const U *sizes,U stride,U *dst,U *nextSizes,
          U nextStride,U *total,U *error,const U *future
#ifdef THROUGH35
          ,U side
#endif
          ){
    extern __shared__ U map[];
    constexpr U length=1u<<(lb-5);
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride || !n)return;
    auto records=reinterpret_cast<const uint2*>(src);
    for(U j=t;j<length;j+=blockDim.x)
        map[j]=BRIDGE35==3?0u:future[p*length+j];
    __syncthreads();
#ifdef FIFO53
    // One queue per warp. No more than 31 old and 32 new IDs coexist.
    for(U j=t;j<n;j+=blockDim.x)mark(map,records[locate(p,j)].y);
    __syncthreads();
    U lane=t&31,head=0,len=0,num=0;
    U *q=map+length+(t>>5)*64;
    for(U j=t-lane;j<n;j+=blockDim.x){
        uint2 e=j+lane<n?records[locate(p,j+lane)]:make_uint2(0,0);
        bool keep=j+lane<n && pair_found(map,e.y);
        U mask=__ballot_sync(~0u,keep);
        U rank=__popc(mask&((1u<<lane)-1));
        if(keep)q[(head+len+rank)&63]=e.x;
        len+=__popc(mask);
        __syncwarp();
        if(len>=32){
            U id=q[head+lane];
            num+=chfast::send<wide?3:0,true>(k,side,id,0,map,dst,nextSizes,nextStride,error);
            head^=32;len-=32;
            __syncwarp();
        }
    }
    if(lane<len)num+=chfast::send<wide?3:0,true>(k,side,q[head+lane],0,map,dst,nextSizes,nextStride,error);
#else
#ifdef CACHED36
    static_assert(BRIDGE35==3 && CACHED36>0);
    uint2 held[CACHED36];
    U start=t+CACHED36*blockDim.x;
    for(U j=start;j<n;j+=blockDim.x)mark(map,records[locate(p,j)].y);
    #pragma unroll
    for(int q=0;q<CACHED36;q++){
        U j=t+q*blockDim.x;
        if(j<n){
            held[q]=records[locate(p,j)];
            mark(map,held[q].y);
        }
    }
    __syncthreads();
    U num=0;
#ifdef QUEUE44
#ifdef EARLY48
    constexpr bool staged48=(extra==0 || extra==EARLY48) && slots==CHAIN_CACHE;
#else
    constexpr bool staged48=extra==0 && slots==CHAIN_CACHE;
#endif
#endif
    #pragma unroll
    for(int q=0;q<CACHED36;q++){
        if(t+q*blockDim.x<n)
            num+=chfast::send<wide?3:0>(k,side,held[q].x,held[q].y,map,dst,nextSizes,nextStride,error);
    }
    for(U j=start;j<n;j+=blockDim.x){
#else
    if constexpr(BRIDGE35==3){
        for(U j=t;j<n;j+=blockDim.x)mark(map,records[locate(p,j)].y);
        __syncthreads();
    }
    U num=0;
#ifdef QUEUE44
#ifdef EARLY48
    constexpr bool staged48=(extra==0 || extra==EARLY48) && slots==CHAIN_CACHE;
#else
    constexpr bool staged48=extra==0 && slots==CHAIN_CACHE;
#endif
#endif
    for(U j=t;j<n;j+=blockDim.x){
#endif
        U loc=locate(p,j);
        uint2 e;
        if constexpr(BRIDGE35==1){
            U i=src[loc];
            e=make_uint2(i,ep(k,2ull*i,lm));
        }else e=records[loc];
#ifdef THROUGH35
        num+=chfast::send<wide?3:0>(k,side,e.x,e.y,map,dst,nextSizes,nextStride,error);
#else
        num+=chfast::send(k,0,e.x,e.y,map,dst,nextSizes,nextStride,error);
#endif
    }
#endif
#ifndef COUNT53
    for(int d=16;d;d/=2)num+=__shfl_down_sync(~0u,num,d);
    if(!(t&31)&&num)atomicAdd(total,num);
#endif
}
#endif
