#pragma once
// Exact C32 V1 for two equally sized owners. Include after Local.
// Caller selects device, clears 131072 cell counters and live[1], checks
// sticky fail, and exchanges/ORs the complete map before direct_lookup.
// All functions enqueue on a.stream. No allocations or host barriers.
#ifndef DV_THREADS
#define DV_THREADS 1024
#endif
#ifndef DV_STRIPE
#define DV_STRIPE 32
#endif
#ifndef DV_PACK
#define DV_PACK 8
#endif
namespace dv32 {
static_assert(FIRST_SLABS==128,"direct V needs equal 2^31-edge owners");
constexpr U groups=8192,regions=16,capacity=11264;
constexpr U partitions=regions*groups, slots=partitions*capacity;
constexpr U words=1u<<14,sharedBytes=words*4,localmask=(1u<<19)-1;
constexpr U regionSpan=1u<<27, stripe=DV_STRIPE, threads=DV_THREADS;
static_assert(DV_PACK==1 || DV_PACK==2 || DV_PACK==4 || DV_PACK==8);
static_assert(stripe>=8 && stripe<=capacity && capacity%stripe==0 && stripe%8==0);
static_assert(threads>=32 && threads<=1024 && threads%32==0);
static_assert(sizeof(uint2)==8 && slots==1476395008u);
[[maybe_unused]] constexpr L dataBytes=L(slots)*sizeof(uint2),flagBytes=L(slots)/8;

// Keep all active append heads for one input region on adjacent pages.
// Flags are laid out by logical [cell][slot/32], independent of striping.
__device__ __forceinline__ U addr(U region,U group,U slot){
    return region*(groups*capacity)+((slot/stripe)*groups+group)*stripe+slot%stripe;
}
__device__ __forceinline__ void store(Key key,U owner,U local,U region,U* counts,
                                      uint2* records,U* fail){
    U v=hash_ep<1>(key,owner+local,~0u);
    U group=v>>19;
    U pos=atomicAdd(counts+region*groups+group,1u);
    if(pos<capacity)records[addr(region,group,pos)]=make_uint2(local,v&localmask);
    else atomicOr(fail,4u);
}

__global__ void scatter(Key key,U owner,U region,const U* live,U* counts,
                        uint2* records,U* fail){
    U lane=threadIdx.x&31u;
#if DV_PACK==1
    U i=region*regionSpan+blockIdx.x*256+threadIdx.x;
    if(live[i>>5]&(1u<<lane))store(key,owner,i,region,counts,records,fail);
#else
    // Each warp owns DV_PACK aligned words. No partial tiles in a region.
    __shared__ unsigned char dense[256*DV_PACK];
    U origin=(threadIdx.x&~31u)*DV_PACK;
    U base=region*regionSpan+blockIdx.x*(256*DV_PACK)+origin;
    U n=0;
    #pragma unroll
    for(U w=0;w<DV_PACK;w++){
        U bits=live[(base>>5)+w];
        U rank=n+__popc(bits&((1u<<lane)-1u));
        if(bits&(1u<<lane))dense[origin+rank]=static_cast<unsigned char>(w*32+lane);
        n+=__popc(bits);
    }
    __syncwarp();
    for(U j=lane;j<n;j+=32)
        store(key,owner,base+dense[origin+j],region,counts,records,fail);
#endif
}

// One CTA owns all 524288 endpoint bits for this prefix. No region can
// be tested before all 16 regions and both GPU owners have contributed.
template<bool lookup>
__global__ void __launch_bounds__(threads) visit(const U* counts,const uint2* records,U* map,U* flags,const U* peer=nullptr){
    extern __shared__ U bitmap[];
    U t=threadIdx.x,group=blockIdx.x;
    U* slice=map+group*words;
    for(U i=t;i<words;i+=threads){
        if constexpr(lookup){
#ifdef DV_PEER
            // Owners have both finished building. Neither map may be reused
            // until both lookups complete. Incoming is free for flags.
            bitmap[i]=slice[i]|peer[group*words+i];
#else
            bitmap[i]=slice[i];
#endif
        }
        else bitmap[i]=0;
    }
    __syncthreads();
    // Count is uniform across the block. Tail lanes vote false and do
    // not access unwritten records. Prefix capacities are warp-aligned.
    #pragma unroll 1
    for(U r=0;r<regions;r++){
        U cell=r*groups+group,n=min(counts[cell],capacity);
        if constexpr(lookup){
            for(U j=t;(j&~31u)<n;j+=threads){
                bool keep=false;
                if(j<n){
                    U x=records[addr(r,group,j)].y;
                    keep=(bitmap[x>>5]>>(x&31u))&1u;
                }
                U m=__ballot_sync(~0u,keep);
                if(!(t&31u))flags[cell*(capacity/32)+(j>>5)]=m;
            }
        }else{
            for(U j=t;j<n;j+=threads){
                U x=records[addr(r,group,j)].y;
                atomicOr(bitmap+(x>>5),1u<<((x&31u)^1u));
            }
        }
    }
    if constexpr(!lookup){
        __syncthreads();
        for(U i=t;i<words;i+=threads)slice[i]=bitmap[i];
    }
}

// Record slots are approximately ID-ordered inside a cell, so sweep the
// same slot window across all groups before advancing within a region.
__global__ void emit(const U* counts,const uint2* records,const U* flags,U* out){
    U group=blockIdx.x,r=blockIdx.z,cell=r*groups+group;
    U j=blockIdx.y*256+threadIdx.x;
    if(j>=min(capacity,counts[cell]))return;
    if(flags[cell*(capacity/32)+(j>>5)]&(1u<<(j&31u))){
        U i=records[addr(r,group,j)].x;
        atomicOr(out+(i>>5),1u<<(i&31u));
    }
}
}

inline void direct_optin(){
    CU(cudaFuncSetAttribute(dv32::visit<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,dv32::sharedBytes));
    CU(cudaFuncSetAttribute(dv32::visit<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,dv32::sharedBytes));
}
inline void direct_scatter(Local& a,int d,Key k){
    for(U region=0;region<dv32::regions;region++)
        dv32::scatter<<<dv32::regionSpan/(256*DV_PACK),256,0,a.stream>>>
            (k,U(d)<<31,region,a.live[0],a.counts,reinterpret_cast<uint2*>(a.data),a.fail);
    CU(cudaGetLastError());
}
inline void direct_build(Local& a){
    dv32::visit<false><<<dv32::groups,dv32::threads,dv32::sharedBytes,a.stream>>>
        (a.counts,reinterpret_cast<const uint2*>(a.data),a.map,nullptr);
    CU(cudaGetLastError());
}
inline void direct_route(Local& a,int d,Key k){
    direct_scatter(a,d,k);
    direct_build(a);
}
inline void direct_lookup(Local& a,const U* peer){
    dv32::visit<true><<<dv32::groups,dv32::threads,dv32::sharedBytes,a.stream>>>
        (a.counts,reinterpret_cast<const uint2*>(a.data),a.map,a.incoming,peer);
    CU(cudaGetLastError());
}
inline void direct_emit(Local& a){
    dv32::emit<<<dim3(dv32::groups,dv32::capacity/256,dv32::regions),256,0,a.stream>>>
        (a.counts,reinterpret_cast<const uint2*>(a.data),a.incoming,a.live[1]);
    CU(cudaGetLastError());
}
