#pragma once
// Include after Buffers, readmap, publish and FUSE_SLABS in peer_cache.cu.
// Replace visit<...> by visit_alt<...> for either pass independently.
// VISIT_STREAM bit 0 streams reads of one-use packet data during build.
// Bit 1 does the same during lookup. The map itself stays cacheable.
// VISIT_BYTES selects byte-granularity lookup (little-endian device only).
#ifndef VISIT_STREAM
#define VISIT_STREAM 3
#endif
static_assert(VISIT_STREAM>=0 && VISIT_STREAM<=3);

namespace visit_direct {
// Extract four 24-bit fragments from a 96-bit group. Keep the high junk
// bits until obtaining a word address, then mask it to the prefix range.
template<bool lookup,int bit>
__device__ __forceinline__ void one(U* base,U frag,U& flags){
    if constexpr(lookup){
#ifdef VISIT_BYTES
        const unsigned char* bytes=reinterpret_cast<const unsigned char*>(base);
        U w=bytes[(frag>>3)&0x1fffffu];
        flags|=((w>>(frag&7u))&1u)<<bit;
#else
        U w=readmap(base,(frag>>5)&0x7ffffu);
        flags|=((w>>(frag&31u))&1u)<<bit;
#endif
    }else{
        atomicOr(base+((frag>>5)&0x7ffffu),1u<<((frag&31u)^1u));
    }
}
template<bool lookup,int bit>
__device__ __forceinline__ void group(U* base,U a,U b,U c,U& flags){
    one<lookup,bit  >(base,a,flags);
    one<lookup,bit+1>(base,__funnelshift_r(a,b,24),flags);
    one<lookup,bit+2>(base,__funnelshift_r(b,c,16),flags);
    one<lookup,bit+3>(base,c>>8,flags);
}
}

template<bool lookup>
__global__ void visit_alt(U start,U shift,const U *counts,Buffers b,U cap,
                          U *map,U slab0=0,U span=0,U *out=nullptr){
    U slab=slab0+blockIdx.y,p=start+blockIdx.z,cell=slab*256+p;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell]))return;
    U idx=cell*cap+q;
    uint4 a; uint2 c;
    if constexpr((VISIT_STREAM & (lookup?2:1))!=0){
        a=__ldcs(b.e0+idx);
        c=__ldcs(b.e1+idx);
    }else{
        a=b.e0[idx];c=b.e1[idx];
    }
    // In C32 a prefix is exactly 2 MiB, aligned to a word. Smaller
    // validation domains below 13 edge bits can start within a word.
    // In those cases add the prefix into each masked fragment instead.
    U top=p<<shift,m=0;
    if(shift>=5){
        U* base=map+(top>>5);
        visit_direct::group<lookup,0>(base,a.x,a.y,a.z,m);
        visit_direct::group<lookup,4>(base,a.w,c.x,c.y,m);
    }else{
        // Non-overlapping prefix and fragment. Truncate padding first.
        U lo=(1u<<shift)-1;
        visit_direct::one<lookup,0>(map,top|(a.x&lo),m);
        visit_direct::one<lookup,1>(map,top|(__funnelshift_r(a.x,a.y,24)&lo),m);
        visit_direct::one<lookup,2>(map,top|(__funnelshift_r(a.y,a.z,16)&lo),m);
        visit_direct::one<lookup,3>(map,top|((a.z>>8)&lo),m);
        visit_direct::one<lookup,4>(map,top|(a.w&lo),m);
        visit_direct::one<lookup,5>(map,top|(__funnelshift_r(a.w,c.x,24)&lo),m);
        visit_direct::one<lookup,6>(map,top|(__funnelshift_r(c.x,c.y,16)&lo),m);
        visit_direct::one<lookup,7>(map,top|((c.y>>8)&lo),m);
    }
    if constexpr(lookup){
#if FUSE_SLABS
        publish(b,idx,m,slab,span,out);
#else
        b.flags[idx]=static_cast<unsigned char>(m);
#endif
    }
}
