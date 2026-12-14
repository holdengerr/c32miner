// Included in tiled after direct_ids. The final source slabs are retained
// across map construction and lookup. Earlier slabs use the split gather.
#if !defined(ROUTE_V1) || !defined(HOT_SLABS) || !defined(ID_ONLY) || defined(SAVE40) || !defined(FAST_ROUTE)
#error "suffix cache requires the RTX split path"
#endif
#if defined(JOIN38) || defined(STRIPE37) || FUSE_SLABS || defined(WIDE_ROUTE) || defined(NARROW39) || defined(VISIT_ALT) || defined(PREFETCH_PACKETS)
#error "suffix cache requires linear 256-bin packets"
#endif
#pragma push_macro("BURST")
#undef BURST
#define BURST 4
#define V_BURST 6
#define HALF_SLAB
#define INLINE_OWNER
#define RING30
#define FIVE30
#define V_COMPACT
#define MARK37
#define EMIT37
#define PEER_LIBRARY
namespace suffix41 {
#include "peer_cache.cu"
}
#pragma pop_macro("BURST")
#undef V_BURST
#undef HALF_SLAB
#undef INLINE_OWNER
#undef RING30
#undef FIVE30
#undef V_COMPACT
#undef MARK37
#undef EMIT37
#undef PEER_LIBRARY
#ifndef U41
#define U41 192
#endif
#ifndef V41
#define V41 128
#endif
static_assert(CACHE41>=1 && CACHE41<=3 && STAGE_PASSES==2);
#ifndef VCAP41
#define VCAP41 3200
#endif
#ifdef AGAIN45
#if !defined(DELAY42) || !defined(EXPAND42) || U41!=256 || V41!=384 || VCAP41!=3072 || CACHE41!=3
#error "AGAIN45 requires the expanded RTX layout"
#endif
static_assert(AGAIN45>0 && AGAIN45<=3);
#endif
template<int side,bool prefix=false> struct Saved41 {
    static constexpr U slabs=prefix?(512-(side?V41:U41)):(CACHE41&(1<<side))?(side?V41:U41):0;
    static_assert(slabs>0 || !(CACHE41&(1<<side)));
    static constexpr U cap=side?VCAP41:4480, span=1u<<23;
    static_assert(cap && cap%32==0);
    static constexpr L entries=L(slabs)*256*cap;
    static constexpr L end=prefix?0:(1ull<<32)-L(slabs)*span;
#ifdef DELAY42
    // Keep the ID and flag planes below B. Endpoint words may extend
    // into B until all V flags are ready, before the first seed store.
#ifdef FUSEV41
#error "delayed seed requires all endpoint reads to finish before seeding"
#endif
#ifdef EXPAND42
    static constexpr L space42=384ull*256*3072*41;
#else
    static constexpr L space42=10640000000ull;
#endif
    static_assert(slabs<=384 && slabs%32==0 && entries*41<=space42);
    // Prefix V runs after suffix seed stores begin. Even its transient
    // endpoint data must end before the seed output at byte 5.2 billion.
    static_assert(!side || entries*(prefix?41:17)<=5200000000ull);
    static constexpr U counterWords=384*256+1;
    suffix41::Buffers buf;
    Saved41(uint4* data):buf{data+entries*17/16,data,
        reinterpret_cast<uint2*>(data+entries*33/16),nullptr,
        reinterpret_cast<unsigned char*>(data)+16*entries}{
        static_assert(entries%16==0);
    }
#else
    static constexpr U counterWords=65536;
    static_assert(slabs<256 && slabs%32==0 && entries*41<=(side?5200000000ull:10640000000ull));
    suffix41::Buffers buf;
    Saved41(uint4* data):buf{data,data+entries,reinterpret_cast<uint2*>(data+2*entries),
                             nullptr,reinterpret_cast<unsigned char*>(data)+40*entries}{}
#endif
    void mark(Key key,const U *live,U *counts,U *map){
        CU(cudaMemset(counts,0,counterWords*4));
        for(U j=0;j<slabs;j+=16)
            suffix41::route<side><<<dim3(256,16),256>>>(key,j,~0u,24,span,U(end),
                side?live+(end>>5):nullptr,counts,buf,cap,counts+counterWords-1);
        CU(cudaGetLastError());
        if constexpr(!prefix){
            for(U p=0;p<256;p+=16)
                suffix41::visit<false><<<dim3((cap+255)/256,slabs,16),256>>>(p,24,counts,buf,cap,map);
            CU(cudaGetLastError());
        }
        U fail;
        CU(cudaMemcpy(&fail,counts+counterWords-1,4,cudaMemcpyDeviceToHost));
        if(fail){fprintf(stderr,"suffix cache capacity exceeded");exit(3);}
    }
    void lookup(Key key,const U *counts,U *map,U *out,U *next,U limit);
};
// Eight threads share a packet. Only repeated copies of its first ID
// are padding. Distinct IDs hashing to the same endpoint must all survive.
template<bool prefix> __global__ void seed41(Key key,const U *counts,suffix41::Buffers buf,U cap,U base,U *out,U *next,U limit,const U* map){
#ifdef ORDER43
    // Within a cohort visit each V prefix across consecutive source slabs.
    // Keep the original physical packet addresses.
#ifdef CP118
    // Only the final retained V window calls seed41 in CP118.
    constexpr U group=CP118;
    static_assert(group>0 && group<=512);
#else
    constexpr U group=prefix?(512-V41):ORDER43;
    static_assert(group>0 && (prefix?(512-V41):V41)%group==0);
#endif
    U linear=blockIdx.z*256+blockIdx.y;
    U slab=(linear/(256*group))*group+linear%group;
    U cell=slab*256+((linear/group)&255);
#else
    U slab=blockIdx.z,cell=slab*256+blockIdx.y;
#endif
#ifdef DECODE75
#if !defined(DENSE43) || defined(FUSE45) || defined(FUSEV41)
#error "DECODE75 needs completed flag bytes and dense output"
#endif
    // Each lane handles 8/width IDs from one packet. Compact before hashing.
    constexpr U width=DECODE75, per=8/width;
    static_assert(width==1 || width==2 || width==4);
    __shared__ U gathered[256], total;
    U t=threadIdx.x,lane=t&31;
    if constexpr(width>1){
        if(!t)total=0;
        __syncthreads();
    }
    if(t<32*width){
        U q=blockIdx.x*32+t/width,idx=cell*cap+q;
        U first=(t%width)*per;
        U mask=q<min(counts[cell],cap)?(buf.flags[idx]>>first)&((1u<<per)-1):0;
        uint4 v=mask?buf.ids[idx]:make_uint4(0,0,0,0);
        U owner=(v.x>>30)|((v.y>>30)<<2)|((v.z>>30)<<4)|((v.w>>30)<<6);
        U low[per];
        #pragma unroll
        for(U k=0;k<per;k++){
            U j=first+k;
            U pair=j<4?(j<2?v.x:v.y):(j<6?v.z:v.w);
            low[k]=(pair>>(15*(j&1)))&32767u;
            if(j && low[k]==(v.x&32767u))mask&=~(1u<<k);
        }
        U n=__popc(mask),sum=n;
        #pragma unroll
        for(U step=1;step<32;step*=2){
            U before=__shfl_up_sync(~0u,sum,step);
            if(lane>=step)sum+=before;
        }
        U off=sum-n;
        if constexpr(width==1){
            if(lane==31)total=sum;
        }else{
            U start=lane==31?atomicAdd(&total,sum):0;
            off+=__shfl_sync(~0u,start,31);
        }
        #pragma unroll
        for(U k=0;k<per;k++)
            if(mask&(1u<<k))gathered[off++]=base+(slab<<23)+(owner<<15)+low[k];
    }
    __syncthreads();
#ifndef SUM75
    if(!t && total)atomicAdd(next,total);
#endif
    if(t>=total)return;
    U i=gathered[t];
#else
    U lane=threadIdx.x&31, j=lane&7,q=blockIdx.x*32+threadIdx.x/8;
#ifdef DENSE43
#ifdef FUSEV41
#error "DENSE43 uses separate flag lookups"
#endif
    // All lanes reach the barriers. Invalid packet slots never load data.
    __shared__ U gathered[256], total;
    U t=threadIdx.x;
    if(!t)total=0;
#ifdef EMPTY91
    // One CTA owns 32 packets of one cell. The earlier marking pass
    // finished in this stream, so every lane sees the same frozen end.
    // Exit uniformly before the barriers, including on zero-count cells.
    const U stop91=min(counts[cell],cap);
    if(blockIdx.x*32u>=stop91)return;
    bool take=q<stop91;
#else
    bool take=q<min(counts[cell],cap);
#endif
    U idx=cell*cap+q;
#ifdef FUSE45
    // Only the prefix has complete disjointness between endpoints and
    // seed output. All lanes, even invalid slots, must reach the barriers.
    if constexpr(prefix){
        if(take){
            uint4 a=buf.e0[idx];uint2 b=buf.e1[idx];
            U x=j<4?a.x:a.w,y=j<4?a.y:b.x,z=j<4?a.z:b.y;
            U fragment=(j&3)==0?x:(j&3)==1?(x>>24)|(y<<8):(j&3)==2?(y>>16)|(z<<16):z>>8;
            U ep=((cell&255u)<<24)|(fragment&0xffffffu);
            take=(map[ep>>5]>>(ep&31))&1u;
        }
    }else{
        take=take && ((buf.flags[idx]>>j)&1u);
    }
#else
    take=take && ((buf.flags[idx]>>j)&1u);
#endif
    uint4 v=take?buf.ids[idx]:make_uint4(0,0,0,0);
#else
    if(q>=min(counts[cell],cap))return;
    U idx=cell*cap+q;
#ifdef FUSEV41
    uint4 a=buf.e0[idx];
    uint2 b=buf.e1[idx];
    U x=j<4?a.x:a.w,y=j<4?a.y:b.x,z=j<4?a.z:b.y;
    U low24;
    switch(j&3){
        case 0:low24=x;break;
        case 1:low24=(x>>24)|(y<<8);break;
        case 2:low24=(y>>16)|(z<<16);break;
        default:low24=z>>8;
    }
    U ep=((cell&255u)<<24)|(low24&0xffffffu);
    if(!((map[ep>>5]>>(ep&31))&1))return;
#else
    if(!(buf.flags[idx]&(1u<<j)))return;
#endif
    uint4 v=buf.ids[idx];
#endif
    U owner=(v.x>>30)|((v.y>>30)<<2)|((v.z>>30)<<4)|((v.w>>30)<<6);
    U pair=j<4?(j<2?v.x:v.y):(j<6?v.z:v.w);
    U low=(pair>>(15*(j&1)))&32767u;
#ifdef DENSE43
    take=take && (!j || low!=(v.x&32767u));
    U bits=__ballot_sync(~0u,take);
    __syncthreads();
    U off=lane==0?atomicAdd(&total,__popc(bits)):0;
    off=__shfl_sync(~0u,off,0);
    if(take)gathered[off+__popc(bits&((1u<<lane)-1))]=base+(slab<<23)+(owner<<15)+low;
    __syncthreads();
#ifndef SUM75
    if(!t && total)atomicAdd(next,total);
#endif
    if(t>=total)return;
    U i=gathered[t];
#else
    if(j && low==(v.x&32767u))return;
    U i=base+(slab<<23)+(owner<<15)+low;
    U bits=__activemask();
    if(lane==U(__ffs(bits)-1))atomicAdd(next,__popc(bits));
    #endif
#endif
    send_u2(key,i,out,next,limit);
}
template<int side,bool prefix> void Saved41<side,prefix>::lookup(Key key,const U *counts,U *map,U *out,U *next,U limit){
#ifdef FUSEU41
    if constexpr(!side){
        static_assert(slabs%FUSEU41==0);
        for(U j=0;j<slabs;j+=FUSEU41)
            suffix41::visit<true><<<dim3((cap+255)/256,FUSEU41,256),256>>>
                (0,24,counts,buf,cap,map,j,span,out+(end>>5));
        CU(cudaGetLastError());
        return;
    }
#endif
#if defined(FUSE45)
#if !defined(DENSE43) || !(AGAIN45&2) || !defined(DELAY42)
#error "FUSE45 requires dense separate prefix seed routing"
#endif
    if constexpr(!side || !prefix){
#elif defined(FUSEV41)
    if constexpr(!side){
#endif
    for(U p=0;p<256;p+=16)
        suffix41::visit<true><<<dim3((cap+255)/256,slabs,16),256>>>(p,24,counts,buf,cap,map);
#if defined(FUSEV41) || defined(FUSE45)
    }
#endif
    if constexpr(side){
        seed41<prefix><<<dim3((cap+31)/32,256,slabs),256>>>(key,counts,buf,cap,U(end),out,next,limit,map);
    }else{
        for(U j=0;j<slabs;j+=16)
            suffix41::emit<<<dim3((cap+255)/256,256,16),256>>>(j,span,counts,buf,cap,out+(end>>5));
    }
    CU(cudaGetLastError());
}
