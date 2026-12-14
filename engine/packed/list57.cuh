#pragma once
#if !defined(PEER_LIBRARY) || !defined(HALF_SLAB) || !defined(INLINE_OWNER) || !defined(PULL31) || !defined(PIPE_PARTS) || defined(EPOCH57) || defined(JOIN38) || defined(TILE56) || defined(OWN56) || defined(GRID55) || defined(CODE52) || defined(SPLIT52) || defined(NARROW39) || defined(OVER50) || defined(STRIPE37) || defined(REPEAT55) || defined(INTER52) || defined(DIRECT_U) || defined(DIRECT_V) || FUSE_SLABS
#error "LIST57 requires regular paired packets"
#endif
static_assert(offsetBits==15 && routeBins==256 && FIRST_SLABS==128 && cells==65536);
static_assert(LIST57<=8 && LIST57>=1 && 256%LIST57==0 && MAX_CAP*256<(1u<<24));
constexpr U groups57=256/LIST57;
#ifdef PACK57
static_assert(LIST57==1);
#endif
// e0 is dead after the last lookup. Use its 16 bytes per packet for
// compact references or full ID records. The union becomes the counters.
__device__ __forceinline__ U tag57(uint4 x){
    return (x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
}
__global__ void bin57(Buffers b,const U* counts,U* sizes,U *out){
    U slab=blockIdx.z,cell=slab*256+blockIdx.y;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(counts[cell],U(MAX_CAP)))return;
    U idx=cell*MAX_CAP+q,m=b.flags[idx];
    if(!m)return;
    uint4 x=b.ids[idx];
    U owner=tag57(x),group=slab*groups57+owner/LIST57;
    U at=atomicAdd(sizes+group,1u);
    // A spill is published directly. finishList57 ORs rather than replacing.
    if(at>=LIMIT57*LIST57){publish(b,idx,m,slab,1u<<23,out);return;}
    U dest=group*(LIMIT57*LIST57)+at;
#ifdef PACK57
    static_assert(LIMIT57<=MAX_CAP);
    b.e0[dest]=make_uint4((x.x&0x3fffffffu)|(m<<30),(x.y&0x3fffffffu)|((m>>2)<<30),
                          (x.z&0x3fffffffu)|((m>>4)<<30),(x.w&0x3fffffffu)|((m>>6)<<30));
#else
    static_assert(LIMIT57<=4*MAX_CAP);
    reinterpret_cast<U*>(b.e0)[dest]=(m<<24)|(idx-slab*(256*MAX_CAP));
#endif
}
__global__ void finishList57(Buffers b,const U* sizes,U* out){
    constexpr U length=1024*LIST57;
    __shared__ U bits[length];
    U group=blockIdx.x,t=threadIdx.x,slab=group/groups57;
    U n=min(sizes[group],U(LIMIT57*LIST57));
    for(U i=t;i<length;i+=blockDim.x)bits[i]=0;
    __syncthreads();
    for(U j=t;j<n;j+=blockDim.x){
        U idx=group*(LIMIT57*LIST57)+j;
#ifdef PACK57
        Buffers local=b;local.ids=b.e0;
        publish(local,idx,tag57(b.e0[idx]),0,0,bits,0);
#else
        U ref=reinterpret_cast<U*>(b.e0)[idx];
        publish(b,slab*(256*MAX_CAP)+(ref&0xffffffu),ref>>24,0,0,bits,LIST57-1);
#endif
    }
    __syncthreads();
    U* target=out+group*length;
    for(U i=t;i<length;i+=blockDim.x)atomicOr(target+i,bits[i]);
}
