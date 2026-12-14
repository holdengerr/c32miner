// Each GPU owns contiguous ID slabs. Exchange opposite-parity maps after a single pass per side.
// CUDA 12.9: nvcc -O3 -std=c++17 -arch=sm_70 peer_cache.cu -o peer_cache
#ifndef CACHE41
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifdef FAST_ROUTE
#include "fast_ep.cuh"
#endif

#endif
#ifndef BURST
#define BURST 3
#endif
#ifndef MAX_CAP
#ifdef HALF_SLAB
#define MAX_CAP 4608
#else
#define MAX_CAP 8832
#endif
#endif
#ifndef V_BURST
#define V_BURST BURST
#endif
static_assert(V_BURST>0 && V_BURST<=16);
static_assert(BURST>0 && BURST<=16);
#ifndef FIRST_SLABS
#define FIRST_SLABS 128
#endif
static_assert(FIRST_SLABS>0 && FIRST_SLABS<256);
// Keep the original equal-share allocation floor for callers that reuse
// the packet arena after UV. Only the locally owned cells are accessed.
#ifdef HALF_SLAB
constexpr U splitBits=1;
#else
constexpr U splitBits=0;
#endif
#if defined(INLINE_OWNER) && !defined(HALF_SLAB)
#error "INLINE_OWNER requires 15-bit source offsets"
#endif
#if defined(MASK38) && !defined(JOIN38)
#error "MASK38 requires JOIN38"
#endif
#ifdef JOIN38
#if !defined(FIVE30) || !defined(RING30) || !defined(INLINE_OWNER) || FUSE_SLABS || defined(VISIT_ALT) || defined(MAP_TILE) || defined(PREFETCH_PACKETS)
#error "JOIN38 needs the regular paired five-byte ring path"
#endif
// The first 128 packets in each cell have implicit 64K owners.
// Only the first flush in the second half can contain both halves.
constexpr U reserved38=128;
#else
constexpr U reserved38=0;
#endif
#ifdef LONG63
#if !defined(WIDE_ROUTE) || !defined(HALF_SLAB) || !defined(FIVE30) || defined(INLINE_OWNER) || defined(JOIN38) || (defined(EPOCH57) && (!defined(TAG63) || !defined(UONLY58) || !defined(COOP58))) || !defined(RING30) || !defined(V_COMPACT)
#error "LONG63 requires 512 bins with explicit owner bytes and 256 slabs"
#endif
// Each 23-bit endpoint leaves room for a full 16-bit ID in FIVE30.
constexpr U offsetBits=16;
#else
constexpr U offsetBits=16-splitBits;
#endif
#ifdef SIX71
#if !defined(GATHER67) || !defined(OVER50) || !defined(RING30) || !defined(FIVE30) || !defined(INLINE_OWNER) || !defined(RESERVE_OWNER) || defined(CODE52) || defined(SPLIT52) || defined(STRIPE37) || defined(SPLIT70) || defined(TRACE69) || defined(ORDER69) || defined(READ68) || defined(REUSE69) || defined(COUNT37) || defined(PREFETCH_PACKETS) || defined(STREAM62) || defined(OWNER50) || defined(TAG63) || defined(ENDS61) || defined(PRELOAD59)
#error "SIX71 requires paired all68 routing and six-slot visitors"
#endif
static_assert(MAX_CAP==6144 && PEER_BURST==4 && V_BURST==6);
constexpr L packetBytes=33;
#elif defined(INLINE_OWNER) && !defined(RESERVE_OWNER)
constexpr L packetBytes=40;
#else
constexpr L packetBytes=41;
#endif
#ifdef WIDE_ROUTE
#if defined(VISIT_ALT) || defined(MAP_TILE) || defined(DIRECT_U) || defined(DIRECT_V)
#error "Wide packets require the regular visitor"
#endif
static_assert(MAX_CAP<=2560, "set wide packet capacity, e.g. 2368");
constexpr U routeBits=9;
#elif defined(NARROW39)
#if !defined(RESERVE_OWNER) || !defined(FIVE30) || !defined(INLINE_OWNER) || defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || defined(JOIN38)
#error "NARROW39 requires the 41-byte regular five-byte staging path"
#endif
constexpr U routeBits=7;
#else
constexpr U routeBits=8;
#endif
constexpr U routeBins=1u<<routeBits;
#ifdef FIVE30
// Standard endpoint lows occupy 24 bits. The extra prefix bit in
// WIDE_ROUTE leaves one spare bit without changing the packet format.
#ifdef LONG63
static_assert(offsetBits==16 && routeBits==9);
#else
static_assert(offsetBits==15 && routeBits<=9);
#endif
using Offset=unsigned char;
#elif defined(SMALL_IDS)
using Offset=unsigned short;
#else
using Offset=U;
#endif
constexpr U cells=(128u<<splitBits)*routeBins;
#ifdef REUSE26
#if !defined(PEER_LIBRARY) || !defined(PAIRED) || !defined(WIDE26) || !defined(FUSED_SEED) || !defined(LOCAL_COUNTS) || !defined(HALF_SLAB) || !defined(INLINE_OWNER)
#error "REUSE26 requires paired WIDE26, FUSED_SEED, LOCAL_COUNTS and inline half slabs"
#endif
#if defined(SPLIT_SEED) || defined(DIRECT_U) || defined(DIRECT_V) || defined(MAP_TILE)
#error "REUSE26 needs regular packet routing and a separate assembled V bitmap"
#endif
static_assert(FIRST_SLABS==128 && MAX_CAP==4480 && packetBytes==40 && cells==65536);
#endif
constexpr U slab_count(int d){return (d?256u-FIRST_SLABS:FIRST_SLABS)<<splitBits;}
constexpr U cell_count(int d){return slab_count(d)*routeBins;}
constexpr L word_offset(int d,L n){return d?(n>>13)*FIRST_SLABS:0;}
constexpr L word_count(int d,L n){return (n>>(13+splitBits))*slab_count(d);}
// One packet serves exactly eight IDs in a single CTA's contiguous
// 65,536-ID range (32,768 with HALF_SLAB). The owner plus the slab reconstructs the ID.
// 16 + 8 endpoint bytes, 16 ID bytes, 1 owner byte, 1 transient mask byte.
#ifdef OWN56
#if !defined(PEER_LIBRARY) || !defined(FIVE30) || !defined(RING30) || !defined(INLINE_OWNER) || !defined(RESERVE_OWNER) || !defined(PULL31) || !defined(PIPE_PARTS) || defined(JOIN38) || defined(GRID55) || defined(TILE56) || defined(VISIT_ALT) || defined(PREFETCH_PACKETS) || defined(STRIPE37) || defined(OVER50) || defined(CODE52) || defined(REPEAT55) || defined(NARROW39) || defined(COUNT37) || FUSE_SLABS
#error "OWN56 needs regular paired inline packets and the spare owner plane"
#endif
static_assert(offsetBits==15 && splitBits==1 && routeBins==256 && reserved38==0);
static_assert(OWN56>0 && OWN56<=12 && GROUP56>0 && GROUP56<=8 && !(GROUP56&(GROUP56-1)));
constexpr U first56=256*OWN56;
static_assert(first56<MAX_CAP);
#else
constexpr U first56=0;
#endif
struct Buffers {
    uint4 *e0, *ids;
    uint2 *e1;
    unsigned char *owner, *flags;
};
#if defined(CODE52) || defined(SPLIT52)
#include "code52.cuh"
#endif
#ifndef CACHE41
template<int side> __device__ __forceinline__ U hash_ep(Key k,U i,U mask) {
#ifdef FAST_ROUTE
    return fast_ep<side>(k,i,mask);
#else
    const L m=2ull*i+side;
    k.d^=m;
    #pragma unroll
    for(int j=0;j<6;j++){
        if(j==2){k.a^=m; k.c^=255;}
        round_sip(k.a,k.b,k.c,k.d);
    }
    return U(k.a^k.b^k.c^k.d)&mask;
#endif
}

#endif
// Within a slab, interleave equally sized runs from all endpoint bins.
__device__ __forceinline__ U packet37(U cell,U cap,U q){
#ifdef TILEOWN56
    static_assert(TILEOWN56>0 && first56%TILEOWN56==0 && (TILEOWN56&(TILEOWN56-1))==0);
    // Primary records are grouped by source. Tail records remain bin-major.
    U base=(cell/routeBins)*routeBins*cap,bin=cell%routeBins;
    if(q<first56)
        return base+(q/TILEOWN56*routeBins+bin)*TILEOWN56+q%TILEOWN56;
    return base+first56*routeBins+bin*(cap-first56)+(q-first56);
#elif defined(STRIPE37)
#if defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || defined(MAP_TILE) || !defined(PEER_LIBRARY)
#error "striped packets require the regular paired visitor"
#endif
    static_assert(STRIPE37>0 && !(STRIPE37&(STRIPE37-1)) && MAX_CAP%STRIPE37==0);
    return (cell/routeBins)*routeBins*cap+
        (q/STRIPE37*routeBins+cell%routeBins)*STRIPE37+q%STRIPE37;
#else
    return cell*cap+q;
#endif
}
#ifdef INTER52
#if defined(CODE52) || defined(SPLIT52) || defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || defined(MAP_TILE) || !defined(FIVE30)
#error "Interleaving requires regular five-byte packets"
#endif
constexpr unsigned stride52=2;
#else
constexpr unsigned stride52=1;
#endif
template<class T> __device__ __forceinline__ void store52(T *dst,T x){
#ifdef STREAM52
    __stcs(dst,x);
#elif defined(GLOBAL52)
    __stcg(dst,x);
#else
    *dst=x;
#endif
}

#ifdef CP102
#if !defined(BLOCK84) || !defined(GATHER67) || !defined(OVER50) || !defined(FIVE30) || !defined(EPOCH57) || !defined(UONLY58) || defined(SPLIT70) || defined(JOIN38) || defined(STRIPE37) || defined(SIX71) || defined(TRACE69) || defined(ORDER69) || defined(PREFETCH_PACKETS) || defined(INTER52) || defined(STREAM62) || defined(OWN56) || defined(TAG63) || defined(ENDS61) || defined(VISIT_ALT) || defined(MAP_TILE) || defined(BINS62) || defined(GRID55) || defined(TILE56) || defined(CACHE41) || FUSE_SLABS
#error "CP102 requires the regular block84 paired visitor and packet layout"
#endif
static_assert(CP102>0 && CP102<=256 && !(CP102&(CP102-1)) && MAX_CAP==4480 &&
              FIRST_SLABS==128 && routeBins==256 && cells==65536);
// Reorder only endpoint planes. Keep IDs, epoch cuts and flags in logical order.
__device__ __forceinline__ U endpoint102(U cell,U q){
    U slab=cell>>8,bin=cell&255u;
    U tile=(slab/CP102)*(MAX_CAP/128)+(q>>7);
    return ((tile*256u+bin)*CP102+slab%CP102)*128u+(q&127u);
}
#endif

__device__ __forceinline__ void put(Buffers b,U cell102,U cap102,U off102,U owner,U x0,U x1,U x2,U x3,
       U x4,U x5,U x6,U x7,U i0,U i1,U i2,U i3,U i4,U i5,U i6,U i7,bool mixed=false){
    U q=packet37(cell102,cap102,off102);
#ifdef CP102
    const U epIndex=endpoint102(cell102,off102);
#else
    const U epIndex=q;
#endif
#ifdef NARROW39
    // Save the 25th endpoint bit per lane in one extra byte.
    b.owner[q]=(x0>>24)|((x1>>24)<<1)|((x2>>24)<<2)|((x3>>24)<<3)|
               ((x4>>24)<<4)|((x5>>24)<<5)|((x6>>24)<<6)|((x7>>24)<<7);
    x0&=0xffffff;x1&=0xffffff;x2&=0xffffff;x3&=0xffffff;
    x4&=0xffffff;x5&=0xffffff;x6&=0xffffff;x7&=0xffffff;
#endif
#ifdef TAG63
#if !defined(LONG63) || defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || defined(NARROW39)
#error "TAG63 requires standard 64K blocks and 23-bit remainders"
#endif
    // 128 owners per slab. Embed seven owner bits in the vacant
    // high bits of seven 24-bit remainders before the scattered store.
    x0|=(owner&1u)<<23; x1|=(owner&2u)<<22;
    x2|=(owner&4u)<<21; x3|=(owner&8u)<<20;
    x4|=(owner&16u)<<19; x5|=(owner&32u)<<18; x6|=(owner&64u)<<17;
#endif
    store52(b.e0+stride52*epIndex,make_uint4(x0|(x1<<24),(x1>>8)|(x2<<16),(x2>>16)|(x3<<8),x4|(x5<<24)));
#ifndef SIX71
    store52(b.e1+epIndex,make_uint2((x5>>8)|(x6<<16),(x6>>16)|(x7<<8)));
#endif
#ifdef INLINE_OWNER
#if defined(JOIN38) && !defined(MASK38)
    if(mixed){
        store52(b.ids+stride52*q,make_uint4(i0|(i1<<16),i2|(i3<<16),i4|(i5<<16),i6|(i7<<16)));
        return;
    }
    i0&=32767;i1&=32767;i2&=32767;i3&=32767;
    i4&=32767;i5&=32767;i6&=32767;i7&=32767;
#endif
    // Every pair of 15-bit offsets leaves room for two CTA index bits.
    #define PACK_ID(a,c,j) ((a)|((c)<<15)|((owner>>(j))<<30))
#ifdef SIX71
    // High 16 endpoint bits share the fourth ID word with owner bits 6:7.
    store52(b.ids+stride52*q,make_uint4(PACK_ID(i0,i1,0),PACK_ID(i2,i3,2),PACK_ID(i4,i5,4),(x5>>8)|((owner>>6)<<30)));
#elif defined(CODE52)
    code52::write(b,q,{owner,{i0,i1,i2,i3,i4,i5,i6,i7}});
#elif defined(SPLIT52)
    auto base=reinterpret_cast<U*>(b.ids);
    reinterpret_cast<uint2*>(base)[q]=make_uint2(PACK_ID(i0,i1,0),PACK_ID(i2,i3,2));
    base[2*code52::N+q]=PACK_ID(i4,i5,4);
    base[3*code52::N+q]=PACK_ID(i6,i7,6);
#else
    store52(b.ids+stride52*q,make_uint4(PACK_ID(i0,i1,0),PACK_ID(i2,i3,2),PACK_ID(i4,i5,4),PACK_ID(i6,i7,6)));
#endif
    #undef PACK_ID
#else
    store52(b.ids+stride52*q,make_uint4(i0|(i1<<16),i2|(i3<<16),i4|(i5<<16),i6|(i7<<16)));
#ifndef TAG63
    b.owner[q]=static_cast<unsigned char>(owner);
#endif
#endif
}
#ifdef RANGE58
#if EPOCH57!=16 || defined(COOP58) || defined(GLOBAL57)
#error "RANGE58 needs 16 owners and ordinary kernel launches"
#endif
static_assert(BATCH57>0 && 256%BATCH57==0);
__device__ __forceinline__ void extend58(Buffers b,U cell,U owner,U lo,U hi){
    U* bounds=reinterpret_cast<U*>(b.owner)+(owner/16)*cells+cell;
    // Invert low so both planes can use max and the same zero clear.
    atomicMax(bounds,MAX_CAP-lo);
    atomicMax(bounds+16*cells,hi);
}
#endif
// Padding repeats one valid pair because both presence and output use OR.
// It is never counted as additional survivors. This representation cannot
// be used for direct append without separately carrying the valid length.
#ifdef ENDS61
#if !defined(UONLY58) || !defined(COOP58) || EPOCH57!=32 || defined(RANGE58) || defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || defined(PRELOAD59) || defined(COUNT37)
#error "ENDS61 needs cooperative U with plain visitors"
#endif
// One cell is served by 32 blocks in a single slab per epoch. Failed
// reservations are rolled back before the lane can ask for another one.
// At most 32*256 transient failures, so neither half can carry.
static_assert(MAX_CAP+32*256<65536);
#ifdef WEAVE61
#ifndef HALF61
#error "WEAVE61 requires HALF61"
#endif
static_assert(WEAVE61 && !(WEAVE61&(WEAVE61-1)) && MAX_CAP%(2*WEAVE61)==0);
__device__ __forceinline__ U weave61(U q,U group){
    return q+(q&~U(WEAVE61-1))+group*WEAVE61;
}
#endif
__device__ __forceinline__ U take61(U *counter,U owner,U cap){
#ifdef HALF61
    static_assert(MAX_CAP%2==0);
    U i=atomicAdd(counter,1u);
    if(i>=cap/2)return cap;
#ifdef WEAVE61
    return weave61(i,(owner>>4)&1u);
#else
    return i+((owner&16u)?cap/2:0);
#endif
#else
    bool reverse=owner&16u;
    U delta=reverse?65536u:1u;
    U old=atomicAdd(counter,delta);
    U lo=old&65535u,hi=old>>16;
    if(lo+hi>=cap){
        atomicSub(counter,delta);
        return cap;
    }
    return reverse?cap-1-hi:lo;
#endif
}
#endif
template<bool tail,int pass61=1> __device__ __forceinline__ void flush(U *counts,Buffers b,U cell,U cap,
        U x[][routeBins],Offset i[][routeBins],U h,U n,U *fail,U owner,bool mixed=false
#ifdef OWN56
        ,U *local56=nullptr
#elif defined(RANGE58)
        ,U *lo58=nullptr,U *hi58=nullptr
#endif
        ){
#ifdef OWN56
    // Only one lane per (source CTA, bin) calls flush. Single spills
    // from other lanes bypass this private prefix.
#ifdef SEQ56
    static_assert(SEQ56<=256 && SEQ56>=GROUP56 && !(SEQ56&(SEQ56-1)));
    // A wave of source CTAs progresses through its bin slots in parallel.
    U off=(*local56<OWN56)?((owner/SEQ56*OWN56+(*local56)++)*SEQ56+owner%SEQ56):first56+atomicAdd(counts+cell,1u);
#else
    U off=(*local56<OWN56)?owner*OWN56+(*local56)++:first56+atomicAdd(counts+cell,1u);
#endif
#else
#ifdef ENDS61
    U off=pass61==0?take61(counts+cell,owner,cap):atomicAdd(counts+cell,1u);
#else
    U off=mixed?blockIdx.x:reserved38+atomicAdd(counts+cell,1u);
#endif
#endif
    if(off>=cap){atomicOr(fail,1u);return;}
#ifdef RANGE58
    *lo58=min(*lo58,off);*hi58=max(*hi58,off+1);
#endif
    U t=threadIdx.x;
#ifdef SIX71
    #define SLOT(j) ((h+((tail && (j)>=n)?0:(j)))&15u)
#else
    #define SLOT(j) (h+((tail && (j)>=n)?0:(j)))
#endif
    #define EIGHT(a) a[SLOT(0)][t],a[SLOT(1)][t],a[SLOT(2)][t],a[SLOT(3)][t],a[SLOT(4)][t],a[SLOT(5)][t],a[SLOT(6)][t],a[SLOT(7)][t]
#ifdef FIVE30
#ifdef NARROW39
    #define X30(j) (x[SLOT(j)][t]&0x1ffffffu)
    #define I30(j) ((x[SLOT(j)][t]>>25)|(U(i[SLOT(j)][t])<<7))
#else
    #define X30(j) (x[SLOT(j)][t]&0xffffffu)
    #define I30(j) ((x[SLOT(j)][t]>>24)|(U(i[SLOT(j)][t])<<8))
#endif
#ifdef SIX71
    #define GROUP30(f) f(0),f(1),f(2),f(3),f(4),f(5),0,0
#else
    #define GROUP30(f) f(0),f(1),f(2),f(3),f(4),f(5),f(6),f(7)
#endif
    put(b,cell,cap,off,owner,GROUP30(X30),GROUP30(I30),mixed);
    #undef GROUP30
    #undef I30
    #undef X30
#else
    put(b,cell,cap,off,owner,EIGHT(x),EIGHT(i));
#endif
    #undef EIGHT
    #undef SLOT
}
#if defined(WIDTH65) || defined(VPAIR65)
#include "batch65.cuh"
#endif
// SPLIT70 bit 0 selects U, bit 1 selects V. Keep 256 CTA lanes and
// 24-bit payloads. A selected side uses two independent queues per lane.
#ifdef SPLIT70
#if !defined(GATHER67) || !defined(OVER50) || !defined(FIVE30) || !defined(RING30) || defined(ENDS61) || defined(TAG63) || defined(STRIPE37) || defined(TRACE69) || defined(ORDER69) || defined(COUNT37) || defined(HALFMARK62) || defined(OWNER50) || defined(WIDE_ROUTE)
#error "SPLIT70 requires ordinary all68 packets"
#endif
static_assert(SPLIT70>=0 && SPLIT70<=3 && MAX_CAP==4608 && routeBins==256 && sizeof(Offset)==1);
template<int side> constexpr U ways70=1+((SPLIT70>>side)&1);
#else
template<int side> constexpr U ways70=1;
#endif
constexpr U routeShared=routeBits==9 ? 16*routeBins*(sizeof(U)+sizeof(Offset)) : 0;
template<int side>
#ifdef COOP58
__device__ __forceinline__
#else
__global__
#endif
void route(Key key,U firstSlab,U mask,U shift,U span,U ownerBase,
                     const U *live,U *counts,Buffers b,U cap,U *fail,L *population=nullptr
#ifdef EPOCH57
                     ,U firstOwner57=0
#endif
                     ){
#ifdef POP30
#if !defined(V_COMPACT) || defined(DIRECT_V) || defined(C32_PREFIX) || !defined(LOCAL_COUNTS)
#error "POP30 needs complete compact V routing and local counts"
#endif
    U survivors=0;
#endif
#ifdef WIDE_ROUTE
    extern __shared__ U arena18[];
    auto x=reinterpret_cast<U (*)[routeBins]>(arena18);
    auto i=reinterpret_cast<Offset (*)[routeBins]>(arena18+16*routeBins);
#else
    __shared__ U x[16*ways70<side>][routeBins];
    __shared__ Offset i[16*ways70<side>][routeBins];
#endif
    __shared__ U used[routeBins*ways70<side>];
#ifndef RING30
    __shared__ U page[routeBins];
#endif
    U source57=blockIdx.x;
#ifdef EPOCH57
    source57+=firstOwner57;
#ifdef RANGE58
    source57+=16*blockIdx.z;
#endif
#endif
    U t=threadIdx.x,slab=firstSlab+blockIdx.y,first=slab*span+(source57<<offsetBits);
    U chunk=min(span,1u<<offsetBits);
    used[t]=0;
#ifdef SPLIT70
    if constexpr(ways70<side> == 2)used[t+routeBins]=0;
    constexpr U ways=ways70<side>;
    cap/=ways;
#endif
#ifndef RING30
    page[t]=0;
#endif
    __syncthreads();
    constexpr U iters=side?V_BURST:BURST;
#ifdef ROUTE91
#if !defined(CACHE41) || !defined(V_COMPACT) || !defined(HALF_SLAB) || defined(CARRY65) || defined(JOIN38) || defined(VPAIR65)
#error "ROUTE91 requires the retained half-slab V compactor"
#endif
    static_assert(routeBins==256 && offsetBits==15 && V_BURST==6);
#endif
#ifdef CARRY65
#if defined(VPAIR65) || !defined(V_COMPACT) || !defined(HALF_SLAB) || defined(JOIN38) || defined(LONG63)
#error "CARRY65 requires V_COMPACT with separate aligned half-slab owners"
#endif
    static_assert(routeBins==256 && offsetBits==15);
    static_assert(V_BURST>=5 && V_BURST<=7 && 32*V_BURST+31<=256);
    static_assert(128%V_BURST!=0 && 128%V_BURST<V_BURST);
    // Each warp appends up to seven words to at most 31 pending offsets.
    // Only the last step drains a partial warp. Its shorter input guarantees
    // room for the residue within the existing unrolled hash loop.
    [[maybe_unused]] U head65=0,carry65=0;
#endif
#ifdef V_COMPACT
    // Each warp owns 32 lanes in each of V_BURST consecutive CTA tiles.
    // The low 16 bits uniquely identify a routed ID within its source CTA.
    // Shared scratch is warp-private. Reuse is fenced by the existing
    // iteration-end block barrier, with no inter-warp compaction atomics.
#ifdef CARRY65
    [[maybe_unused]] __shared__ unsigned short dense[side?(routeBins/32)*256:1];
#else
    [[maybe_unused]] __shared__ unsigned short dense[side?routeBins*V_BURST:1];
#endif
#endif
#ifdef OWN56
    U local56=0;
#define EXTRA56 ,&local56
#elif defined(RANGE58)
    U lo58=MAX_CAP,hi58=0;
#define EXTRA56 ,&lo58,&hi58
#else
#define EXTRA56
#endif
#ifdef PREFIX64
#if !defined(FAST_ROUTE) || !defined(HALF_SLAB) || defined(JOIN38) || defined(LONG63)
#error "PREFIX64 needs one aligned 32K source owner"
#endif
    static_assert(offsetBits==15);
    const auto shared64=prepare64<PREFIX64>(key,(L(first+ownerBase)<<1)|side);
#endif
    U owner=source57;
    bool mixed=false;
#ifdef MASK38
    U high38=0;
#endif
#ifdef JOIN38
    first+=blockIdx.x<<15;
    #pragma unroll 1
    for(U half38=0;half38<2;half38++){
        owner=blockIdx.x*2+half38;
        mixed=half38!=0;
#ifdef MASK38
        // The residue (0..8) is a contiguous prefix of low-half IDs.
        high38=255u<<(used[t]&15u);
        // Finish reading every bin before any warp starts the next tile.
        __syncthreads();
#endif
#endif
    for(U step=0;step<chunk;step+=routeBins*iters){
#ifdef V_COMPACT
#ifdef CARRY65
        [[maybe_unused]] U valid=carry65;
        [[maybe_unused]] const U lane=t&31,origin=(t>>5)*256;
#else
        [[maybe_unused]] U valid=0;
        [[maybe_unused]] const U lane=t&31, origin=(t>>5)*(32*iters);
#endif
        if constexpr(side){
            const U earlier=(1u<<lane)-1u;
#ifdef ROUTE91
            // Each warp owns six consecutive words of the same CTA tile.
            // Fetch once with lanes 0..5, then broadcast each word. All
            // lanes participate even when the last tile has fewer words.
            const U wordBase91=step+origin;
            const U bit91=wordBase91+(lane<<5);
            const U word91=(lane<iters && bit91<chunk)?live[(first+bit91)>>5]:0u;
#endif
            #pragma unroll
            for(U j=0;j<iters;j++){
#ifdef ROUTE91
                U off=wordBase91+(j<<5)+lane;
                U bits=__shfl_sync(~0u,word91,j);
#else
                U off=step+(j<<routeBits)+t;
                // first, chunk and step are warp aligned, so each word is
                // uniform across lanes and a partial last tile reads zero.
                U bits=off<chunk?live[(first+off)>>5]:0u;
#endif
                U rank=valid+__popc(bits&earlier);
#ifdef CARRY65
                if(bits&(1u<<lane)) dense[origin+((head65+rank)&255u)]=static_cast<unsigned short>(off);
#else
                if(bits&(1u<<lane)) dense[origin+rank]=static_cast<unsigned short>(off);
#endif
                valid+=__popc(bits);
            }
#ifdef CARRY65
            // Smaller diagnostic domains can have a full last tile.
            // Disable carry for those domains. POP30 counts IDs at drain.
            carry65=(chunk==(1u<<15) && step+routeBins*iters<chunk)?(valid&31u):0u;
            valid-=carry65;
#endif
#ifdef POP30
            survivors+=valid;
#endif
            __syncwarp();
        }
#endif
        auto enqueue65=[&](U off,U val){
            U p=(val>>shift)&(routeBins-1);
            val&=(1u<<shift)-1;
#ifdef SPLIT70
            U region=(val>>23)&(ways-1);
            U slot=atomicAdd(used+region*routeBins+p,1u);
#else
            U slot=atomicAdd(used+p,1u);
#endif
#ifdef SIX71
            // Low 28 bits count arrivals. High nibble holds the head.
            if((slot&0xfffffffu)<16){
                U s=(slot+(slot>>28))&15u;
#elif defined(RING30)
            // Bit 31 selects the starting half. A tile adds at most 8192.
            if((slot<<1)<32){
                U s=(slot&15u)^((slot>>28)&8u);
#ifdef SPLIT70
                s+=16*region;
#endif
#else
            if(slot<16){
                U s=slot^page[p];
#endif
#ifdef FIVE30
                // 24-bit in-bin endpoint and 15-bit offset, split into 4+1 bytes.
#ifdef NARROW39
                x[s][p]=val|(off<<25);
                i[s][p]=off>>7;
#else
                x[s][p]=val|(off<<24);
#if defined(JOIN38) && !defined(MASK38)
                i[s][p]=(off>>8)|(half38<<7);
#else
                i[s][p]=off>>8;
#endif
#endif
#else
                x[s][p]=val;i[s][p]=off;
#endif
            }else{
                U cell=slab*routeBins+p;
#ifdef SPLIT70
                cell=cell*ways+region;
#endif
#ifdef ENDS61
                U q=side==0?take61(counts+cell,owner,cap):atomicAdd(counts+cell,1u);
#else
                U q=first56+reserved38+atomicAdd(counts+cell,1u);
#endif
#ifdef RANGE58
                if(q<cap)extend58(b,cell,owner,q,q+1);
#endif
                if(q<cap) put(b,cell,cap,q,owner,val,val,val,val,val,val,val,val,
                              off,off,off,off,off,off,off,off);
                else atomicOr(fail,1u);
            }
        };
#if defined(WIDTH65) || defined(VPAIR65)
#ifdef WIDTH65
        constexpr U widthU=WIDTH65;
#else
        constexpr U widthU=1;
#endif
#ifdef VPAIR65
        constexpr U widthV=2;
#else
        constexpr U widthV=1;
#endif
        constexpr U width=side?widthV:widthU;
        static_assert(width==1 || width==2 || width==4);
        if constexpr(width>1){
            constexpr U batches=side?1:iters/width;
            static_assert(side || (iters%width==0 && 32768%(routeBins*iters)==0));
            #pragma unroll
            for(U group=0;group<batches;group++){
                U offs[width],vals[width];
                #pragma unroll
                for(U h=0;h<width;h++){
                    U j=group*width+h;
                    if constexpr(side){
                        U pos=(j<<5)+lane;
                        offs[h]=pos<valid?dense[origin+pos]:0u;
                    }else{
                        offs[h]=step+(j<<routeBits)+t;
                    }
                }
                batch65<width>(shared64,offs,mask,vals);
                #pragma unroll
                for(U h=0;h<width;h++){
                    if(!side || ((h<<5)+lane)<valid)enqueue65(offs[h],vals[h]);
                }
            }
        }
        constexpr U begin65=width==1?0:(side?2:iters);
#else
        constexpr U begin65=0;
#endif
        #pragma unroll
        for(U j=begin65;j<iters;j++){
            U off;
#ifdef V_COMPACT
            if constexpr(side){
                U pos=(j<<5)+lane;
                if(pos>=valid) continue;
#ifdef CARRY65
                off=dense[origin+((head65+pos)&255u)];
#else
                off=dense[origin+pos];
#endif
            }else
#endif
            {
                off=step+(j<<routeBits)+t;
                if(off>=chunk) continue;
                if constexpr(side) if(!(live[(first+off)>>5]&(1u<<((first+off)&31)))) continue;
            }
            U id=first+off;
#ifdef PREFIX64
            U val=block64<PREFIX64>(shared64,off,mask);
#else
            U val=hash_ep<side>(key,id+ownerBase,mask);
#endif

            enqueue65(off,val);
        }
        __syncthreads();
#ifdef SIX71
        U state=used[t],n=state&0xfffffffu,h=state>>28;
        if(n>=6){
            flush<false,side>(counts,b,slab*routeBins+t,cap,x,i,h,6,fail,owner);
            used[t]=(min(n,16u)-6)|((h+6)<<28);
        }
#elif defined(ALT70)
#if SPLIT70!=3
#error "ALT70 requires both queues"
#endif
        // Drain one region per step. The other remains live, including
        // spills, until the next step. Only the last step drains both.
        U active70=(step/(routeBins*iters))&1;
        U &counter=used[t+active70*routeBins],state=counter;
        U n=state&0x7fffffffu,h=(state>>28)&8u;
        if(n>=8){
            flush<false,side>(counts,b,(slab*routeBins+t)*2+active70,cap,x,i,h+16*active70,8,fail,owner);
            counter=(min(n,16u)-8)|((h^8u)<<28);
        }
#elif defined(SPLIT70)
        #pragma unroll
        for(U r=0;r<ways;r++){
            U &counter=used[t+r*routeBins],state=counter;
            U n=state&0x7fffffffu,h=(state>>28)&8u;
            if(n>=8){
                flush<false,side>(counts,b,(slab*routeBins+t)*ways+r,cap,x,i,h+16*r,8,fail,owner);
                counter=(min(n,16u)-8)|((h^8u)<<28);
            }
        }
#else
#ifdef RING30
        U state=used[t],n=state&0x7fffffffu,h=(state>>28)&8u;
#else
        U n=used[t],h=page[t];
#endif
        if(n>=8){
            U tag=owner;
#ifdef MASK38
            if(mixed)tag=high38;
#endif
            flush<false,side>(counts,b,slab*routeBins+t,cap,x,i,h,8,fail,tag,mixed EXTRA56);
            mixed=false;
#ifdef RING30
            used[t]=(min(n,16u)-8)|((h^8u)<<28);
#else
            used[t]=min(n,16u)-8;page[t]=h^8;
#endif
        }
#endif // ordinary single ring
#ifdef CARRY65
        if constexpr(side)head65=(head65+valid)&255u;
#endif
        __syncthreads();
    }
#ifdef RING30
#ifdef JOIN38
        first+=chunk;
    }
#endif
#ifdef SIX71
    // 16 staged entries minus a single six-entry flush leaves at most ten.
    U n=used[t]&0xfffffffu,h=used[t]>>28;
    if(n)flush<true,side>(counts,b,slab*routeBins+t,cap,x,i,h,n,fail,owner);
    if(n>6)flush<true,side>(counts,b,slab*routeBins+t,cap,x,i,(h+6)&15u,n-6,fail,owner);
#elif defined(SPLIT70)
#ifdef ALT70
    {
        U r=1u^(((chunk-1)/(routeBins*iters))&1u);
        U &counter=used[t+r*routeBins],state=counter;
        U n=state&0x7fffffffu,h=(state>>28)&8u;
        if(n>=8){
            flush<false,side>(counts,b,(slab*routeBins+t)*2+r,cap,x,i,h+16*r,8,fail,owner);
            counter=(min(n,16u)-8)|((h^8u)<<28);
        }
    }
#endif
#ifdef MERGE70
    if constexpr(ways==2){
        // Only this lane still owns either queue. The two suffixes
        // may share one packet because all 24 endpoint bits survive.
        U lo=used[t],hi=used[t+routeBins];
        U a=lo&0x7fffffffu,bn=hi&0x7fffffffu;
        if(a && bn && a+bn<=8){
            U start=(lo>>28)&8u,src=16+((hi>>28)&8u);
            #pragma unroll
            for(U j=0;j<7;j++){
                if(j<bn){
                    x[start+a+j][t]=x[src+j][t];
                    i[start+a+j][t]=i[src+j][t];
                }
            }
            used[t]=lo+bn;
            used[t+routeBins]=0;
        }
    }
#endif
    #pragma unroll
    for(U r=0;r<ways;r++){
        U last=used[t+r*routeBins],remain=last&0x7fffffffu;
        if(remain)flush<true,side>(counts,b,(slab*routeBins+t)*ways+r,cap,x,i,16*r+((last>>28)&8u),remain,fail,owner);
    }
#else
    U last=used[t],remain=last&0x7fffffffu;
#ifdef MASK38
    // Padding repeats lane zero, including its high bit.
    if(mixed)owner=(high38&1)?255u:high38&((1u<<remain)-1);
#endif
    if(remain) flush<true,side>(counts,b,slab*routeBins+t,cap,x,i,(last>>28)&8u,remain,fail,owner,mixed EXTRA56);
#endif
#undef EXTRA56
#ifdef RANGE58
    if(hi58)extend58(b,slab*routeBins+t,owner,lo58,hi58);
#endif
#ifdef OWN56
    b.owner[(slab*routeBins+t)*256+owner]=static_cast<unsigned char>(local56);
#endif
#ifdef JOIN38
    // Never consume a stale reserved slot as a successful graph.
    else if(mixed){
        put(b,slab*routeBins+t,cap,blockIdx.x,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
        atomicOr(fail,1u);
    }
#endif
#else
    if(used[t]) flush<true,side>(counts,b,slab*routeBins+t,cap,x,i,page[t],used[t],fail,owner);
#endif
#ifdef POP30
    if constexpr(side) if(!(t&31))atomicAdd(population,L(survivors));
#endif
}

#ifdef PREFETCH_PACKETS
#if defined(VISIT_ALT) || FUSE_SLABS
#error "packet lookahead requires standalone original visits"
#endif
#ifndef PREFETCH_LOOKUP
#define PREFETCH_LOOKUP PREFETCH_PACKETS
#endif
#endif
#ifndef VISIT_THREADS
#define VISIT_THREADS 256
#endif
#ifdef PREFETCH_PACKETS
constexpr U buildTile=VISIT_THREADS*PREFETCH_PACKETS, lookupTile=VISIT_THREADS*PREFETCH_LOOKUP;
#else
constexpr U buildTile=VISIT_THREADS, lookupTile=VISIT_THREADS;
#endif
static_assert(VISIT_THREADS>=32 && VISIT_THREADS<=1024 && VISIT_THREADS%32==0);
__device__ __forceinline__ U readmap(const U* map,U i){
#ifdef LOOKUP_CG
    return __ldcg(map+i);
#elif defined(LOOKUP_LDG)
    return __ldg(map+i);
#else
    return map[i];
#endif
}
__device__ __forceinline__ void publish(Buffers b,U idx,U m,U slab,U span,U* out,U ownerMask56=255
#ifdef PRELOAD59
    ,const uint4* preload=nullptr
#endif
    ){
#if (CLEAR78 & 2) && defined(CACHE41)
    // Only U publishes here on the single-card path. V still consumes positive flags.
    m=(~m)&255u;
#endif
    if(!m) return;
#ifdef CODE52
    auto s=code52::read(b,idx);
    const U origin=(slab*span)|(s.o<<offsetBits);
    #pragma unroll
    for(int j=0;j<8;++j){
        if((m&(1u<<j)) && (!j || s.i[j]!=s.i[0])){
            U id=origin|s.i[j];
            atomicOr(out+(id>>5),1u<<(id&31));
        }
    }
#else
#ifdef SPLIT52
    auto raw=reinterpret_cast<const U*>(b.ids);
    uint2 v=reinterpret_cast<const uint2*>(raw)[idx];
    uint4 ids=make_uint4(v.x,v.y,raw[2*code52::N+idx],raw[3*code52::N+idx]);
#else
#ifdef PRELOAD59
    uint4 ids=preload?*preload:b.ids[stride52*idx];
#else
    uint4 ids=b.ids[stride52*idx];
#endif
#endif
#ifdef EMIT37
#if !defined(INLINE_OWNER) && !defined(LONG63)
#error "EMIT37 requires packed owner offsets"
#endif
    // Only elide repeated IDs. Different IDs may share the same endpoint.
#if (CLEAR78 & 2) && defined(CACHE41)
    #define ONE(ii,j) if((m&(1u<<(j))) && (!(j) || (ii)!=(ids.x&((1u<<offsetBits)-1)))) {U id=base|(ii); atomicAnd(out+(id>>5),~(1u<<(id&31)));}
#else
    #define ONE(ii,j) if((m&(1u<<(j))) && (!(j) || (ii)!=(ids.x&((1u<<offsetBits)-1)))) {U id=base|(ii); atomicOr(out+(id>>5),1u<<(id&31));}
#endif
#else
    #define ONE(ii,j) if(m&(1u<<(j))){U id=base|(ii); atomicOr(out+(id>>5),1u<<(id&31));}
#endif
#ifdef INLINE_OWNER
    U owner=(ids.x>>30)|((ids.y>>30)<<2)|((ids.z>>30)<<4)|((ids.w>>30)<<6);
    U base=(slab*span)|((owner&ownerMask56)<<offsetBits);
    #define PAIR(v,j) ONE((v)&32767u,j) ONE(((v)>>15)&32767u,j+1)
#else
    U base=(slab*span)|((U(b.owner[idx])&ownerMask56)<<offsetBits);
    #define PAIR(v,j) ONE((v)&65535u,j) ONE((v)>>16,j+1)
#endif
    PAIR(ids.x,0)
    PAIR(ids.y,2)
    PAIR(ids.z,4)
#ifndef SIX71
    PAIR(ids.w,6)
#endif
    #undef PAIR
    #undef ONE
#endif
}
#ifdef EPOCH57
#include "epoch57.cuh"
#ifdef COOP58
#include "coop58.cuh"
#endif
#elif defined(LIST57)
#include "list57.cuh"
#endif
#ifndef FUSE_SLABS
#define FUSE_SLABS 0
#endif
static_assert(FUSE_SLABS>=0 && FUSE_SLABS<=256);
// Build a full map across all local slabs before exchange.
// Persist the byte masks until the second, ID-major traversal.
#ifdef GRID55
#if !defined(PULL31) || !defined(PIPE_PARTS) || defined(VISIT_ALT) || defined(PREFETCH_PACKETS) || defined(JOIN38) || FUSE_SLABS || defined(OVER50) || defined(REPEAT55)
#error "GRID55 requires ordinary pipelined packets"
#endif
static_assert(GRID55>0);
#endif
#ifdef TILE56
#if !defined(PULL31) || !defined(PIPE_PARTS) || defined(OVER50) || defined(JOIN38) || defined(REPEAT55) || defined(GRID55) || defined(PREFETCH_PACKETS) || defined(VISIT_ALT) || FUSE_SLABS || defined(CACHE41)
#error "TILE56 needs the ordinary synchronized PULL31 union"
#endif
static_assert(FIRST_SLABS==128 && splitBits==1 && routeBins==256 && 256%TILE56==0);
#endif
#if defined(READ68) || defined(BINMARK68)
#if !defined(GATHER67) || defined(HALFMARK62) || defined(LOOK37) || defined(TAG63) || defined(NARROW39) || defined(PARITY55) || !defined(MARK37) || defined(PREFETCH_PACKETS)
#error "CP68 expects eight 24-bit endpoints on the paired GATHER67 path"
#endif
static_assert(routeBits==8 && routeBins==256);
#endif
#ifdef READ68
static_assert(READ68>=1 && READ68<=3);
// Four adjacent 24-bit endpoints in three 32-bit words. Extract the
// in-bin address directly, leaving just the bit number in the low field.
__device__ __forceinline__ U four68(const U* bin,U l,U d,U r){
    constexpr U drop=READ68==1?5:3;
    constexpr U mask=(1u<<(24-drop))-1;
    constexpr U bit=(1u<<drop)-1;
    U addr[4]={(l>>drop)&mask,__funnelshift_r(l,d,24+drop)&mask,
               __funnelshift_r(d,r,16+drop)&mask,r>>(8+drop)};
    U pos[4]={l,l>>24,d>>16,r>>8};
    U result=0;
    #pragma unroll
    for(int i=0;i<4;i++){
#if READ68==1
        U value=bin[addr[i]];
#elif READ68==2
        U value=reinterpret_cast<const unsigned char*>(bin)[addr[i]];
#else
        U value=__ldg(reinterpret_cast<const unsigned char*>(bin)+addr[i]);
#endif
        result|=((value>>(pos[i]&bit))&1u)<<i;
    }
    return result;
}
#endif
template<bool lookup,bool loop55=false,bool fused56=false,bool dual61=false,U ways=1> __global__ void visit(U start,U shift,const U *counts,Buffers b,U cap,U *map,U slab0=0,U span=0,U *out=nullptr){
    U slab=slab0+blockIdx.y,p=start+blockIdx.z/ways;
#ifdef HALFMARK62
#if !defined(UONLY58) || !defined(PULL31) || PIPE_PARTS!=16 || defined(BINS62) || defined(OVER50) || defined(REPEAT55) || defined(VISIT_ALT) || defined(PREFETCH_PACKETS) || !defined(MARK37) || defined(NARROW39)
#error "HALFMARK62 needs ordinary 24-bit packets"
#endif
    if constexpr(!lookup)p=start+(blockIdx.z>>1);
#endif
#ifdef BINS62
#if !defined(UONLY58) || !defined(PULL31) || PIPE_PARTS!=16 || defined(TILE56) || defined(GRID55) || defined(OVER50) || defined(VISIT_ALT) || defined(ENDS61) || FUSE_SLABS
#error "BINS62 requires paired U-only cooperative scheduling and full 16-bin visits"
#endif
#ifndef READ62
#define READ62 BINS62
#endif
    // Each 16-bin peer segment remains independent. Adjacent blocks
    // alternate between G nearby cells of the same source slab.
    constexpr U g62=lookup?READ62:BINS62;
    static_assert(g62 && 16%g62==0 && routeBins==256);
    if constexpr(g62>1){
        U row=blockIdx.z*256+blockIdx.y;
        slab=(row/g62)%256;
        p=start+(row/(256*g62))*g62+row%g62;
    }
#endif
#ifdef TILE56
    if constexpr(fused56){
        slab=slab0+blockIdx.z*TILE56+(blockIdx.y%TILE56);
        p=blockIdx.y/TILE56;
    }
#endif
#ifdef CP102
    // Traverse one 128-packet stripe across adjacent slabs before advancing.
    // The last padded stripe is rejected by the regular per-cell bound.
    static_assert(ways==1 && VISIT_THREADS==256);
    U linear102=((blockIdx.y%CP102)*gridDim.x+blockIdx.x)*256u+threadIdx.x;
    slab=slab0+(blockIdx.y/CP102)*CP102+((linear102>>7)%CP102);
#endif
    U cell=(slab*routeBins+p)*ways+blockIdx.z%ways;
#ifdef PREFETCH_PACKETS
    constexpr U batch=lookup ? PREFETCH_LOOKUP : PREFETCH_PACKETS;
    static_assert(batch>=1 && batch<=4);
    U q=blockIdx.x*blockDim.x*batch+threadIdx.x;
    U end=min(cap,reserved38+counts[cell]);
    if(q>=end)return;
    uint4 aa[batch];uint2 cc[batch];
    #pragma unroll
    for(U j=0;j<batch;j++){
        U off=q+j*blockDim.x;
        if(off<end){
            aa[j]=b.e0[cell*cap+off];
            cc[j]=b.e1[cell*cap+off];
        }
    }
    #pragma unroll
    for(U j=0;j<batch;j++){
    U off=q+j*blockDim.x;
    if(off>=end)break;
    U idx=cell*cap+off,top=p<<shift; [[maybe_unused]] U m=0;
    uint4 a=aa[j];uint2 c=cc[j];
#else
#ifdef CP102
    U q=(linear102/(128u*CP102))*128u+(linear102&127u);
#else
    U q=blockIdx.x*blockDim.x+threadIdx.x;
#endif
#ifdef ENDS61
    if constexpr(dual61){
        U c=counts[cell],left=c&65535u,right=c>>16;
#ifdef HALF61
#ifdef WEAVE61
        U pos=(q/(2*WEAVE61))*WEAVE61+(q%WEAVE61);
        if(pos>=((q&WEAVE61)?right:left))return;
#else
        if(q<cap/2 ? q>=left : q>=cap/2+right)return;
#endif
#else
#ifdef GAP61
        if(q>=cap || (q>=left && q<cap-right))return;
#else
        if(q>=left+right)return;
        if(q>=left)q+=cap-left-right;
#endif
#endif
    }else{
        if(q>=min(cap,counts[cell]))return;
    }
#else
    U end55=min(cap,first56+reserved38+counts[cell]);
    if(q>=end55)return;
#endif
#ifdef GRID55
    do{
#endif
#ifdef OWN56
#ifdef SEQ56
    U owner56=q/(SEQ56*OWN56)*SEQ56+q%SEQ56;
    U ordinal56=(q/SEQ56)%OWN56;
#else
    U owner56=q/OWN56,ordinal56=q%OWN56;
#endif
    if(q<first56 && ordinal56>=b.owner[cell*256+owner56]){
        if constexpr(lookup)b.flags[packet37(cell,cap,q)]=0;
        return;
    }
#endif
    U idx=packet37(cell,cap,q),top=p<<shift; [[maybe_unused]] U m=0;
#if defined(RANGE58) && defined(CHECK57)
    if constexpr(!lookup){
        uint4 v=b.ids[idx];
        U owner=(v.x>>30)|((v.y>>30)<<2)|((v.z>>30)<<4)|((v.w>>30)<<6);
        const U *r=reinterpret_cast<const U*>(b.owner)+(owner/16)*cells+cell;
        if(q<cap-r[0] || q>=r[16*cells])asm volatile("trap;");
    }
#endif
#ifdef STREAM62
    // Each endpoint packet is consumed once per pass, while bitmap words
    // are reused across many packets in the same prefix.
    uint4 a=__ldcs(b.e0+stride52*idx);uint2 c=__ldcs(b.e1+idx);
#else
#ifdef SIX71
    uint4 a=b.e0[stride52*idx];uint2 c=make_uint2(b.ids[stride52*idx].w,0);
#elif defined(CP102)
    U epIndex=endpoint102(cell,q);
    uint4 a=b.e0[epIndex];uint2 c=b.e1[epIndex];
#else
    uint4 a=b.e0[stride52*idx];uint2 c=b.e1[idx];
#endif
#endif
#endif
#ifdef TAG63
    if constexpr(lookup){
        U tag=((a.x>>23)&1u)|((a.y>>14)&2u)|((a.z>>5)&4u)|((a.z>>28)&8u)|
              ((a.w>>19)&16u)|((c.x>>10)&32u)|((c.y>>1)&64u);
        b.owner[idx]=static_cast<unsigned char>(tag);
    }
    // Recover the original endpoints for both marking and lookup.
    a.x&=0xff7fffffu; a.y&=0xffff7fffu; a.z&=0x7fffff7fu;
    a.w&=0xff7fffffu; c.x&=0xffff7fffu; c.y&=0xffffff7fu;
#endif
#ifdef NARROW39
    const U bits39=b.owner[idx];
    #define HIGH39(j) (((bits39>>(j))&1u)<<24)
#else
    #define HIGH39(j) 0u
#endif
#ifdef MARK37
    // Partial packets and single-item spills repeat lane zero. Presence
    // only needs one bit. Every lookup still contributes to its own flag.
#ifdef HALFMARK62
    // Two physical reads. Exactly one half owns each in-bin endpoint.
    #define MARK_UNIQUE(j) if(((x>>23)&1u)==(blockIdx.z&1u) && (!(j) || x!=(top|(a.x&0xffffffu))))
#else
    #define MARK_UNIQUE(j) if(!(j) || x!=(top|HIGH39(0)|(a.x&0xffffffu)))
#endif
#else
    #define MARK_UNIQUE(j)
#endif
// Mark normal bits, swap adjacent bits once in the peer union or at lookup.
#if defined(PARITY55) && (!defined(PULL31) || defined(OWNER50) || defined(CACHE41) || defined(VISIT_ALT) || defined(DIRECT_U) || defined(DIRECT_V) || defined(LOOK37) || !defined(PEER_LIBRARY))
#error "PARITY55 needs ordinary paired PULL31"
#endif
#ifdef PARITY55
    static_assert(PARITY55==1 || PARITY55==2);
    constexpr U markFlip55=0,lookupFlip55=PARITY55==2;
#else
    constexpr U markFlip55=1,lookupFlip55=0;
#endif
#ifdef REUSE69
#if !defined(GATHER67) || defined(BINMARK68) || defined(READ68) || defined(PARITY55) || defined(LOOK37) || defined(TAG63) || defined(NARROW39) || defined(ENDS61) || defined(PREFETCH_PACKETS)
#error "REUSE69 needs ordinary 24-bit packets"
#endif
    static_assert(REUSE69>=1 && REUSE69<=3 && routeBits==8);
    // Keep all later loads independent of the first lookup. Only after
    // packing the results do we restore hit zero to its repeated positions.
    U duplicates69=0;
#if REUSE69==2
    U active69=__activemask();
    int leader69=__ffs(active69)-1;
#endif
    auto hit69=[&](U x,U j){
        if(j==0)return (map[x>>5]>>(x&31))&1u;
        bool same=x==(top|(a.x&0xffffffu));
        duplicates69|=U(same)<<j;
#if REUSE69==1
        U v=map[(same?top:x)>>5];
#elif REUSE69==2
        // Use a participant from this active subset, including partial warps.
        U first=__shfl_sync(active69,x,leader69);
        U v=map[(same?first:x)>>5];
#else
        U v=same?0u:map[x>>5];
#endif
        return (v>>(x&31))&1u;
    };
    #define HIT37(j) hit69(x,j)
#elif defined(LOOK37)
    // Duplicate offsets and true endpoint collisions both share bit zero.
    #define HIT37(j) ((j) && x==(top|HIGH39(0)|(a.x&0xffffffu)) ? m&1u : (readmap(map,x>>5)>>(x&31))&1u)
#else
    #define HIT37(j) ((readmap(map,x>>5)>>((x&31)^lookupFlip55))&1u)
#endif
#ifdef BINMARK68
    if constexpr(!lookup){
        map+=p<<19;
        top=0;
    }
#endif
#ifdef READ68
    if constexpr(lookup){
        const U* bin=map+(p<<19);
        m=four68(bin,a.x,a.y,a.z)|(four68(bin,a.w,c.x,c.y)<<4);
    }else{
#endif
#ifdef CHECK70
    // A merged suffix may contain both halves. The visitor always uses
    // the full in-bin endpoint, even if it is outside this queue's half.
#if defined(SPLIT70) && !defined(MERGE70)
    #define CHECK_BIT70 if constexpr(ways==2){if(((x>>23)&1)!=(cell&1))asm volatile("trap;");}
#else
    #define CHECK_BIT70
#endif
#else
    #define CHECK_BIT70
#endif
    #define DO(xx,j) {U x=top|HIGH39(j)|(xx); CHECK_BIT70 if constexpr(lookup){m|=HIT37(j)<<(j);}else MARK_UNIQUE(j) atomicOr(map+(x>>5),1u<<((x&31)^markFlip55));}
    #define FOUR(l,d,r,j) DO((l)&0xffffffu,j) DO(((l)>>24)|(((d)&65535u)<<8),j+1) DO(((d)>>16)|(((r)&255u)<<16),j+2) DO((r)>>8,j+3)
    FOUR(a.x,a.y,a.z,0)
#ifdef SIX71
    DO(a.w&0xffffffu,4)
    DO((a.w>>24)|((c.x&65535u)<<8),5)
#else
    FOUR(a.w,c.x,c.y,4)
#endif
#ifdef READ68
    }
#endif
#ifdef REUSE69
    if constexpr(lookup)m=(m&~duplicates69)|((0u-(m&1u))&duplicates69);
#endif
    #undef FOUR
    #undef DO
    #undef CHECK_BIT70
    #undef HIT37
    #undef MARK_UNIQUE
    #undef HIGH39
    if constexpr(lookup){
#if defined(CACHE41) && defined(FUSEU41)
        if(out)publish(b,idx,m,slab,span,out);
        else b.flags[idx]=static_cast<unsigned char>(m);
#elif defined(TILE56)
        if constexpr(fused56)publish(b,idx,m,slab,span,out);
        else b.flags[idx]=static_cast<unsigned char>(m);
#elif FUSE_SLABS
        publish(b,idx,m,slab,span,out);
#else
        b.flags[idx]=static_cast<unsigned char>(m);
#endif
    }
#ifdef GRID55
    }while(loop55 && (q+=gridDim.x*blockDim.x)<end55);
#endif
#ifdef PREFETCH_PACKETS
    }
#endif
}
#ifdef VISIT_ALT
#include "visit_alt.cuh"
#define MAP_VISIT visit_alt
#else
#define MAP_VISIT visit
#endif
#if defined(OWN56) && !defined(GLOBAL56)
// One disjoint set of natural ID words per CTA. Process all endpoint
// bins before overwriting the entire output segment, including zeros.
__global__ void primary56(Buffers b,U cap,U *out){
    constexpr U length=GROUP56*1024, chunk=GROUP56*OWN56;
    __shared__ U map[length];
    U t=threadIdx.x,slab=blockIdx.y,group=blockIdx.x;
    for(U j=t;j<length;j+=blockDim.x)map[j]=0;
    __syncthreads();
    for(U j=t;j<chunk*routeBins;j+=blockDim.x){
#ifdef SEQ56
        U owner=group*GROUP56+j%GROUP56,ordinal=(j%chunk)/GROUP56;
        U q=(owner/SEQ56*OWN56+ordinal)*SEQ56+owner%SEQ56;
#else
        U q=group*chunk+j%chunk;
#endif
        U idx=packet37(slab*routeBins+j/chunk,cap,q);
        publish(b,idx,b.flags[idx],0,0,map,GROUP56-1);
    }
    __syncthreads();
    U *target=out+(slab*256/GROUP56+group)*length;
    for(U j=t;j<length;j+=blockDim.x)target[j]=map[j];
}
#endif
#ifdef GRID55
template<bool loop55>
#endif
__global__ void emit(U first,U span,const U *counts,Buffers b,U cap,U *out){
    U slab=first+blockIdx.z,cell=slab*gridDim.y+blockIdx.y;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
#if defined(OWN56) && !defined(GLOBAL56)
    q+=first56;
#endif
    U end55=min(cap,first56+reserved38+counts[cell]);
    if(q>=end55)return;
#ifdef GRID55
    do{
#endif
    U idx=packet37(cell,cap,q);
    U m=b.flags[idx];
#ifdef JOIN38
    if(q<reserved38){
        if(!m)return;
        uint4 ids=b.ids[stride52*idx];
        U base=slab*span|(q<<16);
#ifdef MASK38
        #define BIT38(v,j) if(m&(1u<<(j))){U id=base|(v);atomicOr(out+(id>>5),1u<<(id&31));}
        #define BOTH38(v,j) BIT38(((v)&32767u)|(((v)>>15)&32768u),j) BIT38((((v)>>15)&32767u)|(((v)>>16)&32768u),j+1)
#else
        #define BOTH38(v,j) if(m&(1u<<(j))) {U id=base|((v)&65535u);atomicOr(out+(id>>5),1u<<(id&31));} if(m&(2u<<(j))) {U id=base|((v)>>16);atomicOr(out+(id>>5),1u<<(id&31));}
#endif
        BOTH38(ids.x,0)
        BOTH38(ids.y,2)
        BOTH38(ids.z,4)
        BOTH38(ids.w,6)
        #undef BOTH38
        #undef BIT38
        return;
    }
#endif
    publish(b,idx,m,slab,span,out);
#ifdef GRID55
    }while(loop55 && (q+=gridDim.x*blockDim.x)<end55);
#endif
}

#ifdef MAP_TILE
#ifdef PIPE_PARTS
#error "MAP_TILE uses the serialized exchange"
#endif
#include "map_tile.cuh"
#endif
#ifndef CACHE41
struct Local {
#ifdef MAP_TILE
    U *tileData,*tileSizes;
#ifdef PROFILE_TILE
    cudaEvent_t split[32];
    float scatterMs[2],foldMs[2];
#endif
#endif
    U *counts,*map,*incoming,*live[2],*fail;
    L *total;
    uint4 *data; Buffers buf;
    cudaStream_t stream;
    cudaEvent_t tick[6];
#ifdef PIPE_PARTS
    static_assert(PIPE_PARTS>=2 && PIPE_PARTS<=16 && 16%PIPE_PARTS==0);
    cudaStream_t transfer;
    cudaEvent_t ready[PIPE_PARTS];
#ifdef OVER50
    cudaEvent_t merged50[2];
#if SCHEDULE82 & 1
    cudaEvent_t tail82[PIPE_PARTS-9];
#endif
#endif
#endif
};
#if defined(DIRECT_U) || defined(DIRECT_V)
static_assert(FIRST_SLABS==128);
#if defined(MAP_TILE) || defined(PIPE_PARTS) || FUSE_SLABS
#error "direct routing uses the original map exchange"
#endif
#endif
#ifdef DIRECT_U
#include "direct_u.cuh"
#endif
#if defined(DV_PEER) && !defined(DIRECT_V)
#error "DV_PEER requires DIRECT_V"
#endif
#ifdef DIRECT_V
#include "direct_v.cuh"
#endif
__global__ void merge(U *map, const U *incoming,U words){
    for(U j=blockIdx.x*blockDim.x+threadIdx.x;j<words;j+=blockDim.x*gridDim.x)
        map[j]|=incoming[j];
}
#if defined(OVER50) || defined(OWNER50)
#if !defined(PULL31) || PIPE_PARTS!=16 || !defined(PAIRED) || defined(LOAD32) || defined(STRIPE37)
#error "Use the paired C32 segmented pull path"
#endif
static_assert(routeBins==256 && (MAX_CAP==4480 || MAX_CAP==4608 || MAX_CAP==6144) && FIRST_SLABS==128 && splitBits==1);
#endif
#ifdef OWNER50
// Each device owns a disjoint half of every segment. Read both local
// and remote input once, then publish the same union to both devices.
__global__ void publish50(const uint4* __restrict__ local,const uint4* __restrict__ peer,
                          uint4* __restrict__ out,uint4* __restrict__ other,U count){
    for(U j=blockDim.x*blockIdx.x+threadIdx.x;j<count;j+=blockDim.x*gridDim.x){
        uint4 y=peer[j],x=local[j];
        uint4 z=make_uint4(x.x|y.x,x.y|y.y,x.z|y.z,x.w|y.w);
        out[j]=z;other[j]=z;
    }
}
#endif
#ifdef PULL31
#if defined(DIRECT_U) || defined(DIRECT_V) || defined(MAP_TILE) || FUSE_SLABS || defined(REUSE26)
#error "PULL31 needs regular visits and separate full-size maps"
#endif
static_assert(PULL31>0);
// Each card reads both immutable input planes and writes its own union.
// The launch count limits competition with the concurrent presence kernels.
__device__ __forceinline__ U merge55(U v){
#if defined(PARITY55) && PARITY55==1
    return ((v&0x55555555u)<<1)|((v>>1)&0x55555555u);
#else
    return v;
#endif
}
__global__ void pull31(const uint4* __restrict__ local,const uint4* __restrict__ peer,
                       uint4* __restrict__ result,U vectors){
#ifdef LOAD32
    // All lanes cover a contiguous vector in each stripe. The host guarantees
    // an integral number of complete stripes on both normal and final grids.
    constexpr int k=LOAD32;
    static_assert(k==1 || k==2 || k==4);
    const U stride=blockDim.x*gridDim.x;
    for(U base=blockIdx.x*blockDim.x+threadIdx.x;base<vectors;base+=stride*k){
        uint4 remote[k];
        #pragma unroll
        for(int i=0;i<k;i++)remote[i]=peer[base+i*stride];
        #pragma unroll
        for(int i=0;i<k;i++){
            U j=base+i*stride;
            uint4 x=local[j],y=remote[i];
            result[j]=make_uint4(merge55(x.x|y.x),merge55(x.y|y.y),merge55(x.z|y.z),merge55(x.w|y.w));
        }
    }
#else
    for(U j=blockIdx.x*blockDim.x+threadIdx.x;j<vectors;j+=blockDim.x*gridDim.x){
        uint4 y=peer[j],x=local[j];
        result[j]=make_uint4(merge55(x.x|y.x),merge55(x.y|y.y),merge55(x.z|y.z),merge55(x.w|y.w));
    }
#endif
}
static void combine31(Local *g,int d,L offset,L words,cudaStream_t stream){
#ifdef LOAD32
    constexpr L vectors=(1ull<<32)/(32*4*PIPE_PARTS);
    static_assert(vectors%(256*LOAD32*PULL31)==0 && vectors%(256*LOAD32*LAST32)==0);
    if(words!=vectors*4)throw std::runtime_error("unexpected map segment length");
    const U blocks=offset+words==(1ull<<27)?LAST32:PULL31;
#else
    constexpr U blocks=PULL31;
#endif
#ifdef OWNER50
    if(words%8)throw std::runtime_error("unaligned peer partition");
    offset+=d*(words/2);
    publish50<<<blocks,256,0,stream>>>(reinterpret_cast<uint4*>(g[d].map+offset),
        reinterpret_cast<uint4*>(g[1-d].map+offset),reinterpret_cast<uint4*>(g[d].incoming+offset),
        reinterpret_cast<uint4*>(g[1-d].incoming+offset),U(words/8));
#else
    pull31<<<blocks,256,0,stream>>>(reinterpret_cast<uint4*>(g[d].map+offset),
        reinterpret_cast<uint4*>(g[1-d].map+offset),reinterpret_cast<uint4*>(g[d].incoming+offset),U(words/4));
#endif
    CU(cudaGetLastError());
}
#endif
static void both(Local *g){
    for(int d=0;d<2;++d){
        CU(cudaSetDevice(d));
        CU(cudaStreamSynchronize(g[d].stream));
    }
}
#ifdef REPEAT55
#if !defined(PULL31) || !defined(PIPE_PARTS) || !defined(TIMES37) || defined(OVER50) || defined(POP30) || defined(DIRECT_U) || defined(DIRECT_V) || FUSE_SLABS
#error "REPEAT55 requires paired pipelined PULL31"
#endif
// Diagnostic only. Repeat whole sweeps, keeping exactly one peer exchange.
static int stage55=0,extra55=0;
static int repeats55(int stage){return (stage55==stage || stage55==5)?extra55:0;}
#endif
#ifdef GRID55
#define ARGS55 ,(side==1)
#define EMIT55 emit<(side==1)>
#define TILES55(tile) (side==1?U(GRID55):((cap+tile-1)/tile))
#else
#ifdef SPLIT70
#define ARGS55 ,false,false,false,ways70<side>
#elif defined(ENDS61)
#define ARGS55 ,false,false,(side==0)
#else
#define ARGS55
#endif
#define EMIT55 emit
#define TILES55(tile) ((visitCap+tile-1)/tile)
#endif
#ifdef SCHEDULE82
#if !defined(GATHER67) || !defined(OVER50) || defined(OWNER50) || defined(SIX71) || defined(SPLIT70) || defined(TAG63) || defined(REPEAT55) || FUSE_SLABS
#error "SCHEDULE82 requires the paired standard segmented pull path"
#endif
static_assert(SCHEDULE82>=1 && SCHEDULE82<=3 && MAX_CAP==4480 && PIPE_PARTS==16 && routeBins==256);
#endif
#if defined(POP67) && !defined(GATHER67)
#error "POP67 requires GATHER67"
#endif
#ifdef GATHER67
#if !defined(PAIRED) || !defined(LOCAL_COUNTS) || !defined(UONLY58) || !defined(COOP58) || !defined(EPOCH57) || !defined(PULL31) || PIPE_PARTS!=16 || defined(GLOBAL57) || defined(LIST57) || defined(RANGE58) || defined(SPLIT_SEED) || defined(C32_PREFIX) || defined(TRACE56)
#error "GATHER67 needs paired cooperative U and ordinary V"
#endif
static_assert(slab_count(0)==256 && slab_count(1)==256);
static_assert(GATHER67==0 || GATHER67==1 || GATHER67==2 || GATHER67==4 || GATHER67==8 || GATHER67==16);
#endif
template<int side>
void run(Local *g,Key k,L n,U shift,U cap,float *ms
#ifdef GATHER67
         ,U *assembled=nullptr,int dest=-1
#endif
         ) {
    constexpr U streams70=ways70<side>;
#ifdef CP102
    if(cap!=MAX_CAP || n!=(1ull<<32))throw std::runtime_error("CP102 requires full C32 geometry");
#endif
    U visitCap=cap/streams70;
    U span=U(n>>(8+splitBits)),ctas=std::max(1u,span>>offsetBits);
#ifdef JOIN38
    if(n!=(1ull<<32))throw std::runtime_error("JOIN38 requires C32");
    ctas=reserved38;
#endif
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d]; auto s=a.stream;
#ifdef STRIPE37
        if(cap%STRIPE37)throw std::runtime_error("packet stripe alignment");
#endif
        CU(cudaEventRecord(a.tick[0],s));
#ifdef POP67
        if constexpr(!side)CU(cudaMemsetAsync(a.total,0,8,s));
#endif
        U clearCells=cell_count(d)*streams70;
#ifdef DIRECT_U
        if constexpr(side==0)clearCells=du15::cells;
#endif
#ifdef DIRECT_V
        if constexpr(side==1)clearCells=131072;
#endif
        CU(cudaMemsetAsync(a.counts,0,clearCells*sizeof(U),s));
#ifdef HALF61
#ifndef ENDS61
#error "HALF61 needs ENDS61"
#endif
        if constexpr(!side)CU(cudaMemsetAsync(reinterpret_cast<U*>(a.buf.owner)+epochs57*cells,0,cells*sizeof(U),s));
#endif
#if (!defined(OWN56) || defined(GLOBAL56)) && (!defined(EPOCH57) || defined(GLOBAL57))
        CU(cudaMemsetAsync(a.live[side],0,word_count(d,n)*sizeof(U),s));
#endif
#ifdef DIRECT_U
        if constexpr(side==0){
            du15::route_u(a,d,k);
            CU(cudaEventRecord(a.tick[2],s));
            continue;
        }
#endif
#ifdef DIRECT_V
        if constexpr(side==1){
            direct_scatter(a,d,k);
            CU(cudaEventRecord(a.tick[1],s));
            direct_build(a);
            CU(cudaEventRecord(a.tick[2],s));
            continue;
        }
#endif
#ifdef POP30
        if constexpr(side) CU(cudaMemsetAsync(a.total,0,8,s));
#endif
        CU(cudaMemsetAsync(a.map,0,n/8,s));
#ifdef REPEAT55
        for(int rep=0;rep<=repeats55(1);rep++){
            if(rep)CU(cudaMemsetAsync(a.counts,0,clearCells*sizeof(U),s));
#endif
#ifdef EPOCH57
        if(ctas!=owners57 || n!=(1ull<<32) || cap!=MAX_CAP)throw std::runtime_error("epoch geometry");
#ifdef RANGE58
        CU(cudaMemsetAsync(a.buf.owner,0,32*cells*sizeof(U),s));
        for(U j=0;j<slab_count(d);j+=BATCH57)
            route<side><<<dim3(16,BATCH57,16),routeBins,routeShared,s>>>(k,j,U(n-1),shift,span,U(word_offset(d,n)<<5),a.live[0],a.counts,a.buf,cap,a.fail,a.total,0);
#elif defined(COOP58)
#ifdef UONLY58
        if constexpr(side==1){
            CU(cudaMemsetAsync(a.live[side],0,word_count(d,n)*sizeof(U),s));
            for(U j=0;j<slab_count(d);j+=16)
                normal58<<<dim3(ctas,16),routeBins,routeShared,s>>>(k,j,shift,span,U(word_offset(d,n)<<5),a.live[0],a.counts,a.buf,a.fail);
        }else
#endif
        {
            launch58<side>(k,shift,span,U(word_offset(d,n)<<5),a.live[0],a.counts,a.buf,a.fail,s);
        }
#else
        for(U j=0;j<slab_count(d);j+=BATCH57){
            U batch=std::min(U(BATCH57),slab_count(d)-j);
            for(U e=0;e<epochs57;e++){
                route<side><<<dim3(EPOCH57,batch),routeBins,routeShared,s>>>(k,j,U(n-1),shift,span,U(word_offset(d,n)<<5),a.live[0],a.counts,a.buf,cap,a.fail,a.total,e*EPOCH57);
                CU(cudaGetLastError());
                CU(cudaMemcpyAsync(reinterpret_cast<U*>(a.buf.owner)+e*cells+j*routeBins,
                    a.counts+j*routeBins,batch*routeBins*sizeof(U),cudaMemcpyDeviceToDevice,s));
            }
        }
#endif
#else
        for(U j=0;j<slab_count(d);j+=16)
            route<side><<<dim3(ctas,std::min(16u,slab_count(d)-j)),routeBins,routeShared,s>>>(k,j,U(n-1),shift,span,U(word_offset(d,n)<<5),a.live[0],a.counts,a.buf,cap,a.fail,a.total);
#endif
        CU(cudaGetLastError());
#ifdef REPEAT55
        }
#endif
        CU(cudaEventRecord(a.tick[1],s));
#ifdef PIPE_PARTS
        // A prefix becomes immutable as soon as its presence kernels finish.
        // The outgoing copy reads only that prefix and writes the peer's
        // incoming plane. Neither map may be merged until both copies finish.
        constexpr U width=routeBins/PIPE_PARTS;
        static_assert(width%16==0,"each peer segment must contain whole 16-bin launches");
        [[maybe_unused]] const L words=n/(32*PIPE_PARTS);
#ifdef REPEAT55
        // No peer may read the private map until the last pass.
        for(int rep=0;rep<repeats55(2);rep++){
            for(U p=0;p<routeBins;p+=16)
                MAP_VISIT<false ARGS55><<<dim3(TILES55(buildTile),slab_count(d),16),VISIT_THREADS,0,s>>>(p,shift,a.counts,a.buf,cap,a.map);
            CU(cudaGetLastError());
            CU(cudaMemsetAsync(a.map,0,n/8,s));
        }
#endif
#ifdef HALFMARK62
        constexpr U buildZ62=32;
#else
        constexpr U buildZ62=16;
#endif
        for(U part=0;part<PIPE_PARTS;part++){
            for(U p=part*width;p<(part+1)*width;p+=16)
                MAP_VISIT<false ARGS55><<<dim3(TILES55(buildTile),slab_count(d),buildZ62*streams70),VISIT_THREADS,0,s>>>(p,shift,a.counts,a.buf,visitCap,a.map);
            CU(cudaGetLastError());
            CU(cudaEventRecord(a.ready[part],s));
#ifndef PULL31
            CU(cudaStreamWaitEvent(a.transfer,a.ready[part],0));
            CU(cudaMemcpyPeerAsync(g[1-d].incoming+part*words,1-d,a.map+part*words,d,words*sizeof(U),a.transfer));
#endif
        }
        CU(cudaEventRecord(a.tick[2],s));
    }
#ifdef PULL31
#ifdef OVER50
    if(n!=(1ull<<32) || cap!=MAX_CAP)throw std::runtime_error("C32 overlap layout");
    constexpr L slice50=(1ull<<29)/PIPE_PARTS;
    constexpr U gate50=(L(cells)*MAX_CAP+slice50-1)/slice50;
#ifdef SIX71
    static_assert(gate50==12);
#else
    static_assert(gate50==9);
#endif
#endif
    // Enqueue waits only after both devices have recorded this run's events.
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto stream=g[d].transfer;
        const L piece=n/(32*PIPE_PARTS);
        for(U part=0;part<PIPE_PARTS;part++){
            CU(cudaStreamWaitEvent(stream,g[d].ready[part],0));
            CU(cudaStreamWaitEvent(stream,g[1-d].ready[part],0));
            combine31(g,d,part*piece,piece,stream);
#ifdef OVER50
            if(part+1==gate50)CU(cudaEventRecord(g[d].merged50[0],stream));
#if SCHEDULE82 & 1
            if(part>=gate50)CU(cudaEventRecord(g[d].tail82[part-gate50],stream));
#else
            if(part+1==PIPE_PARTS)CU(cudaEventRecord(g[d].merged50[1],stream));
#endif
#endif
        }
    }
#endif
#ifndef OVER50
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        CU(cudaStreamSynchronize(g[d].transfer));
    }
#endif
#else
#ifdef MAP_TILE
        for(U p=0;p<routeBins;p+=16){
            scatter_tile<<<dim3(slab_count(d),16),256,0,s>>>(p,a.counts,a.buf,cap,a.map,a.tileData,a.tileSizes);
            CU(cudaGetLastError());
#ifdef PROFILE_TILE
            CU(cudaEventRecord(a.split[p/8],s));
#endif
            fold_tile<<<dim3(tileBins,16),TILE_THREADS,0,s>>>(p,slab_count(d),a.tileData,a.tileSizes,a.map);
#ifdef PROFILE_TILE
            CU(cudaEventRecord(a.split[p/8+1],s));
#endif
            CU(cudaGetLastError());
        }
#else
        for(U p=0;p<routeBins;p+=16)
            MAP_VISIT<false ARGS55><<<dim3(TILES55(buildTile),slab_count(d),16),VISIT_THREADS,0,s>>>(p,shift,a.counts,a.buf,cap,a.map);
#endif
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[2],s));
    }
    both(g);
    // Neither sender can mutate its local map before both reads finish.
#ifdef DV_PEER
    if constexpr(side==0)
#endif
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
#ifdef PULL31
        combine31(g,d,0,n/32,g[d].stream);
#else
        CU(cudaMemcpyPeerAsync(g[d].incoming,d,g[1-d].map,1-d,n/8,g[d].stream));
#endif
    }
#endif
#ifndef OVER50
    both(g);
#endif
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d]; auto s=a.stream;
#ifdef OVER50
        // Slab-major flags alias the first 280 MiB of the 512 MiB map.
        // Both readers must finish those nine segments before any flag store.
        for(int i=0;i<2;++i)CU(cudaStreamWaitEvent(s,g[i].merged50[0],0));
#endif
#ifdef DV_PEER
        if constexpr(side==0)
#endif
#ifdef PULL31
        // Both peer reads have completed. Reuse the local input as flags.
        U* unionMap=a.incoming;
        a.buf.flags=reinterpret_cast<unsigned char*>(a.map);
#if defined(EPOCH57) && defined(TAG63)
        // U snapshots occupy the owner plane until lookup decodes tags.
        // Preserve them past all flags in the dead local presence map.
        static_assert(L(cells)*MAX_CAP+L(epochs57)*cells*4 <= (1ull<<29));
        if constexpr(!side)CU(cudaMemcpyAsync(a.buf.flags+L(cells)*MAX_CAP,a.buf.owner,
            L(epochs57)*cells*4,cudaMemcpyDeviceToDevice,s));
#endif
#else
            merge<<<1024,256,0,s>>>(a.map,a.incoming,U(n/32));
        U* unionMap=a.map;
#endif
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[3],s));
#ifdef DIRECT_U
        if constexpr(side==0){
            du15::finish_u(a);
            CU(cudaEventRecord(a.tick[5],s));
            continue;
        }
#endif
#ifdef DIRECT_V
        if constexpr(side==1){
            direct_lookup(a,g[1-d].map);
            CU(cudaEventRecord(a.tick[4],s));
            direct_emit(a);
            CU(cudaEventRecord(a.tick[5],s));
            continue;
        }
#endif
#ifdef TILE56
        // Both transfer streams have completed. Only the peer union has
        // all parity counterparts. Iterate source groups in grid z.
        if constexpr((FUSE56 & (1<<side))!=0){
            constexpr U threads=THREAD56;
            visit<true,false,true><<<dim3((cap+threads-1)/threads,routeBins*TILE56,slab_count(d)/TILE56),threads,0,s>>>
                (0,shift,a.counts,a.buf,cap,unionMap,0,span,a.live[side]);
            CU(cudaGetLastError());
            CU(cudaEventRecord(a.tick[4],s));
            CU(cudaEventRecord(a.tick[5],s));
            continue;
        }
#endif
        // Incoming is no longer needed after the OR. The flag array aliases
        // it entirely, so lookups cannot launch before the same-stream merge.
#if FUSE_SLABS
        // Limit the live output working set while traversing all endpoint buckets.
        for(U j=0;j<slab_count(d);j+=FUSE_SLABS)
            MAP_VISIT<true ARGS55><<<dim3(TILES55(lookupTile),std::min(U(FUSE_SLABS),slab_count(d)-j),routeBins),VISIT_THREADS,0,s>>>
                (0,shift,a.counts,a.buf,cap,a.map,j,span,a.live[side]);
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[4],s));
#else
#ifdef REPEAT55
        for(int rep=0;rep<=repeats55(3);rep++)
#endif
        for(U p=0;p<routeBins;p+=16){
#ifdef OVER50
#if SCHEDULE82 & 1
            // The first nine segments protect both readers of the 280 MiB
            // flag footprint. Beyond that each pull writes its local union
            // only. The final local wait and both(g) fence both pull streams
            // before either input bitmap can be recycled.
            if(p>=16*gate50)CU(cudaStreamWaitEvent(s,a.tail82[p/16-gate50],0));
#else
            if(p==16*gate50){
                for(int i=0;i<2;++i)CU(cudaStreamWaitEvent(s,g[i].merged50[1],0));
            }
#endif
#endif
            MAP_VISIT<true ARGS55><<<dim3(TILES55(lookupTile),slab_count(d),16*streams70),VISIT_THREADS,0,s>>>(p,shift,a.counts,a.buf,visitCap,unionMap);
        }
        CU(cudaGetLastError());
        CU(cudaEventRecord(a.tick[4],s));
#ifdef REPEAT55
        for(int rep=0;rep<=repeats55(4);rep++){
            if(rep)CU(cudaMemsetAsync(a.live[side],0,word_count(d,n)*sizeof(U),s));
#endif
#ifdef LIST57
        CU(cudaMemsetAsync(a.incoming,0,groups57*256*sizeof(U),s));
        bin57<<<dim3((MAX_CAP+255)/256,256,256),256,0,s>>>(a.buf,a.counts,a.incoming,a.live[side]);
        CU(cudaGetLastError());
        finishList57<<<groups57*256,256,0,s>>>(a.buf,a.incoming,a.live[side]);
        CU(cudaGetLastError());
#elif defined(EPOCH57) && !defined(GLOBAL57)
#ifdef UONLY58
        if constexpr(side==1){
            for(U j=0;j<slab_count(d);j+=16){
                emit<<<dim3(TILES55(VISIT_THREADS),routeBins*streams70,16),VISIT_THREADS,0,s>>>(j,span,a.counts,a.buf,visitCap,a.live[side]);
#if GATHER67 > 0
                // A launch finishes 16 slabs. Prior map waits have consumed
                // ready[], so reuse it to fence immutable slices for DMA.
                constexpr U batch67=16*GATHER67;
                if(d!=dest && (j+16)%batch67==0){
                    U first=j+16-batch67;
                    L start=L(first)*(span/32);
                    L len=L(batch67)*(span/32);
                    auto done=a.ready[first/batch67];
                    CU(cudaEventRecord(done,s));
                    CU(cudaStreamWaitEvent(a.transfer,done,0));
                    CU(cudaMemcpyPeerAsync(assembled+word_offset(d,n)+start,dest,
                        a.live[1]+start,d,len*sizeof(U),a.transfer));
                }
#endif
            }
        }else
#endif
        {
            finish57<<<dim3(segments57,slab_count(d)),THREAD57,chunk57*words63*4,s>>>(a.buf,visitCap,a.live[side],a.fail
#ifdef POP67
                ,a.total
#endif
                );
        }
        CU(cudaGetLastError());
#else
#if defined(OWN56) && !defined(GLOBAL56)
        primary56<<<dim3(256/GROUP56,slab_count(d)),256,0,s>>>(a.buf,cap,a.live[side]);
        CU(cudaGetLastError());
#ifdef TRACE56
        CU(cudaMemsetAsync(a.total,0,8,s));
        pop<<<1024,256,0,s>>>(a.live[side],word_count(d,n),a.total);
        CU(cudaGetLastError());
#endif
        constexpr U overflow56=(MAX_CAP-first56+VISIT_THREADS-1)/VISIT_THREADS;
#else
        const U overflow56=TILES55(VISIT_THREADS);
#endif
        for(U j=0;j<slab_count(d);j+=16)
            EMIT55<<<dim3(overflow56,routeBins,std::min(16u,slab_count(d)-j)),VISIT_THREADS,0,s>>>(j,span,a.counts,a.buf,cap,a.live[side]);
        CU(cudaGetLastError());
#endif
#ifdef REPEAT55
        }
#endif
#endif
        CU(cudaEventRecord(a.tick[5],s));
    }
    both(g);
    CU(cudaSetDevice(0));
#ifdef PROFILE_TILE
    g[0].scatterMs[side]=g[0].foldMs[side]=0;
    for(int j=0;j<32;j+=2){
        float t;
        CU(cudaEventElapsedTime(&t,j?g[0].split[j-1]:g[0].tick[1],g[0].split[j]));
        g[0].scatterMs[side]+=t;
        CU(cudaEventElapsedTime(&t,g[0].split[j],g[0].split[j+1]));
        g[0].foldMs[side]+=t;
    }
#endif
    for(int j=0;j<5;j++) CU(cudaEventElapsedTime(ms+j,g[0].tick[j],g[0].tick[j+1]));
}
#undef ARGS55
#undef EMIT55
#undef TILES55
#undef MAP_VISIT
inline int init_pair(Local *g,L n,L b,U cap,L reserve_packets){
#ifdef PULL31
    if(b!=32 || n!=(1ull<<32) || L(cell_count(0))*cap>n/8 || L(cell_count(1))*cap>n/8)return 5;
#endif
    if(splitBits && b<14){fprintf(stderr,"half slabs require word-aligned spans\n");return 5;}
    int devices=0;
    CU(cudaGetDeviceCount(&devices));
    if(devices<2){fprintf(stderr,"two visible GPUs required\n");return 6;}
    for(int d=0;d<2;d++){
        int allowed=0;
        CU(cudaDeviceCanAccessPeer(&allowed,d,1-d));
        if(!allowed){fprintf(stderr,"peer access unsupported %d->%d\n",d,1-d);return 6;}
    }
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto rc=cudaDeviceEnablePeerAccess(1-d,0);
        if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CU(rc);
#if defined(EPOCH57) && !defined(GLOBAL57)
        CU(cudaFuncSetAttribute(finish57,cudaFuncAttributeMaxDynamicSharedMemorySize,chunk57*words63*4));
#endif
        char pci[64]{};
        CU(cudaDeviceGetPCIBusId(pci,sizeof(pci),d));
#if defined(WIDE_ROUTE) && defined(COOP58)
        CU(cudaFuncSetAttribute(sweep58<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,routeShared));
#ifdef UONLY58
        CU(cudaFuncSetAttribute(normal58,cudaFuncAttributeMaxDynamicSharedMemorySize,routeShared));
#else
        CU(cudaFuncSetAttribute(sweep58<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,routeShared));
#endif
#elif defined(WIDE_ROUTE)
        CU(cudaFuncSetAttribute(route<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,routeShared));
        CU(cudaFuncSetAttribute(route<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,routeShared));
#endif
        const L packets=L(cell_count(d))*cap;
        const L arena=std::max(packets,reserve_packets);
        const L liveWords=word_count(d,n);
        L arenaBytes=packetBytes*arena;
        U ncounts=cell_count(d)*std::max(ways70<0>,ways70<1>);
#if defined(DIRECT_U) || defined(DIRECT_V)
        if(b!=32){fprintf(stderr,"direct maps require C32\n");return 5;}
#endif
#ifdef DIRECT_U
        arenaBytes=std::max(arenaBytes,du15::bytes);
        ncounts=du15::cells;
        du15::optin();
#endif
#ifdef DIRECT_V
        if(arenaBytes<dv32::dataBytes || n/8<dv32::flagBytes)return 5;
        ncounts=std::max(ncounts,131072u);
        direct_optin();
#endif
#ifdef REUSE26
        // All four UV planes die before seed. Keep the assembled V bitmap
        // separate in Engine. Only a.data owns the shared storage.
        const L uvOffset=packetBytes*packets;
        const L uvEnd=uvOffset+2*(n/8)+2*liveWords*sizeof(U);
        if(b!=32 || n!=(1ull<<32) || cap!=MAX_CAP || packets>n/8 ||
           uvEnd>arenaBytes || arenaBytes%16){
            fprintf(stderr,"invalid REUSE26 arena layout\n");return 5;
        }
        const L bytes=arenaBytes+ncounts*sizeof(U)+12;
#else
        const L bytes=arenaBytes+2*liveWords*sizeof(U)+n/8+std::max(n/8,packets)+ncounts*sizeof(U)+12;
#endif
        fprintf(stderr,"peer_cache device=%d pci=%s bits=%llu cap=%u slabs=%u word_offset=%llu words=%llu allocation_bytes=%llu\n",
                d,pci,b,cap,slab_count(d),word_offset(d,n),liveWords,bytes);
        auto &a=g[d];
        CU(cudaStreamCreateWithFlags(&a.stream,cudaStreamNonBlocking));
        for(auto &e:a.tick) CU(cudaEventCreate(&e));
#ifdef PIPE_PARTS
#if SCHEDULE82 & 2
        int least82,greatest82;
        CU(cudaDeviceGetStreamPriorityRange(&least82,&greatest82));
        CU(cudaStreamCreateWithPriority(&a.transfer,cudaStreamNonBlocking,greatest82));
#else
        CU(cudaStreamCreateWithFlags(&a.transfer,cudaStreamNonBlocking));
#endif
        for(auto &e:a.ready) CU(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
#ifdef OVER50
        for(auto &e:a.merged50) CU(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
#if SCHEDULE82 & 1
        for(auto &e:a.tail82) CU(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
#endif
#endif
#endif
#ifdef MAP_TILE
        if(b!=32){fprintf(stderr,"tiled map needs 32 bits\n");return 5;}
        L groups=16ull*slab_count(d)*tileBins;
        if(groups*TILE_CAP>0xffffffffull)return 5;
        a.tileData=allocate<U>(groups*TILE_CAP);
        a.tileSizes=allocate<U>(groups);
#ifdef PROFILE_TILE
        for(auto &e:a.split) CU(cudaEventCreate(&e));
#endif
#endif
        a.counts=allocate<U>(ncounts);
#ifndef REUSE26
        a.map=allocate<U>(n/32);a.incoming=allocate<U>(std::max(n/32,packets/4));
        a.live[0]=allocate<U>(liveWords);a.live[1]=allocate<U>(liveWords);
#endif
        a.fail=allocate<U>(1);a.total=allocate<L>(1);
        // Single contiguous arena. The host can reuse it once all UV output
        // has been consumed. Every plane starts on a 16-byte boundary.
        a.data=allocate<uint4>(arenaBytes/16);
#ifdef REUSE26
        a.map=reinterpret_cast<U*>(a.data+uvOffset/16);
        a.incoming=a.map+n/32;
        a.live[0]=a.incoming+n/32;
        a.live[1]=a.live[0]+liveWords;
#endif
        a.buf.e0=a.data;
        a.buf.ids=a.data+(stride52==2?1:packets);
        a.buf.e1=reinterpret_cast<uint2*>(a.data+2*packets);
#if defined(INLINE_OWNER) && !defined(RESERVE_OWNER)
        a.buf.owner=nullptr;
#else
        a.buf.owner=reinterpret_cast<unsigned char*>(a.data)+(packetBytes-1)*packets;
#endif
        a.buf.flags=reinterpret_cast<unsigned char*>(a.incoming);
    }
    return 0;
}
#ifndef PEER_LIBRARY
int main(int argc,char **argv){
    if(argc<6||argc>8){fprintf(stderr,"usage: peer_cache BITS K0 K1 K2 K3 [reps] [outputPrefix]\n");return 1;}
    const L b=number(argv[1]),reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-routeBits),cap=U(((MAX_CAP-64)*n)>>32)+64; const L packets=L(cells)*cap;
    Local g[2]{};
    if(int status=init_pair(g,n,b,cap,packets)) return status;
    using Clock=std::chrono::steady_clock;
    for(U r=0;r<reps;r++){
        float ms[10];
        auto start=Clock::now();
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            CU(cudaMemsetAsync(g[d].fail,0,4,g[d].stream));
        }
        run<0>(g,k,n,shift,cap,ms);
        auto mid=Clock::now();
        run<1>(g,k,n,shift,cap,ms+5);
        auto stop=Clock::now();
        L cnt[2]={};
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            U error;
            CU(cudaMemcpy(&error,g[d].fail,4,cudaMemcpyDeviceToHost));
            if(error){fprintf(stderr,"device %d packet overflow\n",d);return 3;}
            for(int side=0;side<2;side++){
                CU(cudaMemset(g[d].total,0,8));
                pop<<<1024,256>>>(g[d].live[side],word_count(d,n),g[d].total);
                CU(cudaGetLastError());
                L count;
                CU(cudaMemcpy(&count,g[d].total,8,cudaMemcpyDeviceToHost));
                cnt[side]+=count;
            }
        }
#ifdef PROFILE_TILE
        printf(R"({"scatter_u_ms":%.5f,"fold_u_ms":%.5f,"scatter_v_ms":%.5f,"fold_v_ms":%.5f,)",g[0].scatterMs[0],g[0].foldMs[0],g[0].scatterMs[1],g[0].foldMs[1]);
#else
        printf("{");
#endif
        printf("\"bits\":%llu,\"rep\":%u,\"burst\":%u,\"cap\":%u,\"first_slabs\":%u,\"peer_bytes_each_way\":%llu,\"u_count\":%llu,\"v_count\":%llu,\"route_u_ms\":%.4f,\"map_u_ms\":%.4f,\"exchange_u_ms\":%.4f,\"lookup_u_ms\":%.4f,\"emit_u_ms\":%.4f,\"gather_u_ms\":%.4f,\"route_v_ms\":%.4f,\"map_v_ms\":%.4f,\"exchange_v_ms\":%.4f,\"lookup_v_ms\":%.4f,\"emit_v_ms\":%.4f,\"gather_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",
          b,r,U(BURST),cap,U(FIRST_SLABS),n/4,cnt[0],cnt[1],
          ms[0],ms[1],ms[2],ms[3],ms[4],ms[3]+ms[4],
          ms[5],ms[6],ms[7],ms[8],ms[9],ms[8]+ms[9],
          std::chrono::duration<double,std::milli>(mid-start).count(),
          std::chrono::duration<double,std::milli>(stop-start).count());
        fflush(stdout);
    }
    if(argc>7) for(int side=0;side<2;side++){
        char path[4096];int len=snprintf(path,sizeof(path),"%s.%c.bin",argv[7],side?'v':'u');
        if(len<0||len>=int(sizeof(path))) return 5;
        FILE* f=fopen(path,"wb");if(!f){perror(path);return 5;}
        std::vector<U> h(1<<20);
        for(int d=0;d<2;d++){
            CU(cudaSetDevice(d));
            for(L j=0;j<word_count(d,n);j+=h.size()){
                size_t span=size_t(std::min<L>(word_count(d,n)-j,h.size()));
                CU(cudaMemcpy(h.data(),g[d].live[side]+j,span*4,cudaMemcpyDeviceToHost));
                if(fwrite(h.data(),4,span,f)!=span) return 5;
            }
        }
        if(fclose(f)) return 5;
    }
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto &a=g[d];
#ifdef MAP_TILE
#ifdef PROFILE_TILE
        for(auto e:a.split) CU(cudaEventDestroy(e));
#endif
        CU(cudaFree(a.tileData));CU(cudaFree(a.tileSizes));
#endif
        CU(cudaFree(a.counts));CU(cudaFree(a.map));CU(cudaFree(a.incoming));
        CU(cudaFree(a.live[0]));CU(cudaFree(a.live[1]));CU(cudaFree(a.fail));
        CU(cudaFree(a.total));CU(cudaFree(a.data));
#ifdef PIPE_PARTS
        CU(cudaStreamDestroy(a.transfer));
        for(auto e:a.ready) CU(cudaEventDestroy(e));
#ifdef OVER50
        for(auto e:a.merged50) CU(cudaEventDestroy(e));
#if SCHEDULE82 & 1
        for(auto e:a.tail82) CU(cudaEventDestroy(e));
#endif
#endif
#endif
        CU(cudaStreamDestroy(a.stream));
        for(auto e:a.tick) CU(cudaEventDestroy(e));
    }
    return 0;
}
#endif






#endif // standalone peer execution
