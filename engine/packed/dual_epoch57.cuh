#pragma once
#ifdef CLEARPAIR78
#if !defined(UONLY58) || !defined(POP67) || !defined(EMIT37) || defined(SIX71) || defined(PRELOAD59)
#error "CLEARPAIR78 requires all68 U-only finish with eight-ID packets"
#endif
#endif
#if !defined(PEER_LIBRARY) || !defined(HALF_SLAB) || !defined(RING30) || !defined(FIVE30) || (!defined(INLINE_OWNER) && !defined(TAG63)) || !defined(RESERVE_OWNER) || !defined(PULL31) || !defined(PIPE_PARTS) || defined(JOIN38) || defined(TILE56) || defined(OWN56) || defined(GRID55) || defined(CODE52) || defined(SPLIT52) || defined(NARROW39) || (defined(OVER50) && (!defined(GATHER67) || defined(TAG63) || defined(BINS63) || defined(OWNER50))) || defined(STRIPE37) || defined(POP30) || defined(REPEAT55) || defined(DIRECT_U) || defined(DIRECT_V) || FUSE_SLABS
#error "EPOCH57 requires the standard paired packet and owner storage"
#endif
#ifndef THREAD57
#define THREAD57 256
#endif
constexpr U words63=1u<<(offsetBits-5),owners57=1u<<(23-offsetBits);
static_assert((offsetBits==15 || offsetBits==16) && (routeBins==256 || routeBins==512) && FIRST_SLABS==128 && cells==256*routeBins);
static_assert(EPOCH57>=1 && EPOCH57<=owners57 && owners57%EPOCH57==0 && BATCH57>0 && BATCH57<=256);
static_assert(THREAD57>=32 && THREAD57<=1024 && THREAD57%32==0);
#ifdef CP104
#if !defined(POP67) || !defined(UONLY58) || !defined(COOP58) || !defined(EMIT37) || !defined(PRELOAD59) || !defined(INLINE_OWNER) || defined(ENDS61) || defined(RANGE58) || defined(SPLIT70) || defined(INTER52) || defined(SIX71) || defined(CLEARPAIR78) || defined(TAG63) || defined(WEAVE61)
#error "CP104 requires the block84 U path and preloaded ID records"
#endif
static_assert(words63==1024 && owners57==256 && routeBins==256 && EPOCH57==32 && BATCH57<=5);
// Host launch uses chunk57 for dynamic shared memory and segments57 for the grid.
constexpr U chunk57=24,segments57=owners57/EPOCH57;
static_assert(chunk57*words63*sizeof(U)==96*1024);
#else
constexpr U chunk57=EPOCH57*words63<16384?EPOCH57:16384/words63,segments57=owners57/chunk57;
#endif
constexpr U epochs57=owners57/EPOCH57;
static_assert(epochs57*sizeof(U)<=MAX_CAP);
// The stream snapshots dense counters in the otherwise unused owner plane.
// Consecutive snapshots delimit a group of contiguous natural ID ranges.
#if defined(OVER50)
static_assert(routeBins==256 && (MAX_CAP==4480 || MAX_CAP==4608 || MAX_CAP==6144) && PIPE_PARTS==16);
#endif
#ifdef CP104
// One block owns a complete 128 KiB output interval. Its first 96 KiB is
// staged in shared memory. The rest is updated in the final output directly.
__global__ void finish57(Buffers b,U cap,U *out,U *fail,L *total){
    extern __shared__ U bits[];
    constexpr U sharedWords=chunk57*words63, allWords=EPOCH57*words63;
    const U t=threadIdx.x,e=blockIdx.x,slab=blockIdx.y;
    const U* cuts=reinterpret_cast<const U*>(b.owner);
    U* target=out+(slab*segments57+e)*allWords;
    for(U i=t;i<sharedWords;i+=blockDim.x)bits[i]=0;
    for(U i=sharedWords+t;i<allWords;i+=blockDim.x)target[i]=0;
    __syncthreads();
    for(U bin=t>>5;bin<routeBins;bin+=blockDim.x/32){
        U cell=slab*routeBins+bin;
        U lo=e?cuts[(e-1)*cells+cell]:0,hi=cuts[e*cells+cell];
        if(hi>cap || lo>hi){if(!(t&31))atomicOr(fail,1u);continue;}
        for(U q=lo+(t&31);q<hi;q+=32){
            U idx=cell*cap+q;
            uint4 x=b.ids[idx];
            U rejects=255u^b.flags[idx];
            U owner=(x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
            if(owner/EPOCH57!=e){atomicOr(fail,2u);continue;}
            // Keep address spaces explicit. publish suppresses tail duplicates.
            if((owner&31u)<chunk57)
                publish(b,idx,rejects,0,0,bits,31u,&x);
            else
                publish(b,idx,rejects,0,0,target,31u,&x);
        }
    }
    // No other CTA accesses this range. Both atomic destinations are
    // complete before reading, complementing and counting the result.
    __syncthreads();
    U count=0;
    for(U i=t;i<sharedWords;i+=blockDim.x){
        U x=~bits[i];
        target[i]=x;
        count+=__popc(x);
    }
    for(U i=sharedWords+t;i<allWords;i+=blockDim.x){
        U x=~target[i];
        target[i]=x;
        count+=__popc(x);
    }
    for(int d=16;d;d/=2)count+=__shfl_down_sync(~0u,count,d);
    if(!(t&31))atomicAdd(total,L(count));
}
#else
__global__ void finish57(Buffers b,U cap,U *out,U *fail
#ifdef POP67
                         ,L *total
#endif
                         ){
    extern __shared__ U bits[];
    constexpr U length=chunk57*words63;
    const U t=threadIdx.x,seg=blockIdx.x,e=seg/(EPOCH57/chunk57),slab=blockIdx.y;
#ifdef TAG63
    const U *cuts=reinterpret_cast<const U*>(b.flags+L(cells)*MAX_CAP);
#else
    const U *cuts=reinterpret_cast<const U*>(b.owner);
#endif
    for(U i=t;i<length;i+=blockDim.x)bits[i]=0;
    __syncthreads();
    constexpr U bins70=routeBins*ways70<0>;
    for(U bin=t>>5;bin<bins70;bin+=blockDim.x/32){
        U cell=slab*bins70+bin;
#ifdef RANGE58
        U lo=cap-cuts[e*cells+cell],hi=cuts[(e+16)*cells+cell];
        if(!hi)continue;
#else
        U lo=e?cuts[(e-1)*cells*ways70<0>+cell]:0,hi=cuts[e*cells*ways70<0>+cell];
#ifdef ENDS61
        if(seg&1){
#ifdef HALF61
#ifdef WEAVE61
            lo>>=16;hi>>=16;
#else
            lo=cap/2+(lo>>16);hi=cap/2+(hi>>16);
#endif
#else
            U a=cap-(hi>>16);
            hi=cap-(lo>>16);lo=a;
#endif
        }else{
            lo&=65535u;hi&=65535u;
        }
#endif
#endif
        if(hi>cap || lo>hi){if(!(t&31))atomicOr(fail,1u);continue;}
        for(U q=lo+(t&31);q<hi;q+=32){
#ifdef WEAVE61
            U idx=cell*cap+weave61(q,seg&1u);
#else
            U idx=cell*cap+q;
#endif
#ifdef TAG63
            U owner=b.owner[idx];
#ifdef CHECK57
            if(owner/EPOCH57!=e)atomicOr(fail,2u);
#endif
            if(owner/chunk57!=seg)continue;
#elif defined(CHECK57) || (EPOCH57>16 && !defined(ENDS61)) || defined(RANGE58)
#ifdef PRELOAD59
            U flags=b.flags[idx];
#endif
            uint4 x=b.ids[stride52*idx];
            U owner=(x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
#if defined(CHECK57) && !defined(RANGE58)
            if(owner/EPOCH57!=e)atomicOr(fail,2u);
#ifdef ENDS61
            if(owner/chunk57!=seg)atomicOr(fail,4u);
#endif
#endif
            if(owner/chunk57!=seg)continue;
#endif
#ifdef CLEARPAIR78
            // Record rejected IDs, then complement the completed shared
            // words while exporting. Every natural U ID was routed once.
            publish(b,idx,255u^b.flags[idx],0,0,bits,chunk57-1);
#elif defined(PRELOAD59)
            publish(b,idx,flags,0,0,bits,chunk57-1,&x);
#else
            publish(b,idx,b.flags[idx],0,0,bits,chunk57-1);
#endif
        }
    }
    __syncthreads();
    U* target=out+(slab*segments57+seg)*length;
#ifdef POP67
    // These pieces are disjoint. Count while each final word is in a register.
    U count=0;
    for(U i=t;i<length;i+=blockDim.x){
        U x=bits[i];
#ifdef CLEARPAIR78
        x=~x;
#endif
        target[i]=x;
        count+=__popc(x);
    }
    for(int d=16;d;d/=2)count+=__shfl_down_sync(~0u,count,d);
    if(!(t&31))atomicAdd(total,L(count));
#else
    for(U i=t;i<length;i+=blockDim.x)target[i]=bits[i];
#endif
}
#endif
