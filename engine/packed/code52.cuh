// Eight 15-bit offsets in one 32K-source group. Store the low ten bits
// of each plus an 8-bit owner and one byte of layout information.
// A 40-bit side channel exactly recovers every exceptional tuple.
#if !defined(RESERVE_OWNER) || !defined(INLINE_OWNER) || defined(NARROW39) || defined(JOIN38) || defined(WIDE_ROUTE) || defined(CACHE41)
#error "Coded packets require standard 256-bin paired routing with owner storage"
#endif
static_assert(MAX_CAP==4480 && splitBits==1 && routeBins==256);
namespace code52 {
constexpr U N=cells*MAX_CAP;
struct Offsets {U o,i[8];};
struct Record {U a,b,c,d,e;};
__device__ __forceinline__ Record encode(Offsets s){
    const U *i=s.i;
    U hi[8];
    #pragma unroll
    for(int j=0;j<8;j++)hi[j]=i[j]>>10;
    U tag=hi[0];
#ifdef STEPS52
    // Each transition must be exactly 0 or 1. No ordering assumption
    // for incomplete pages, compacted V input, or skipped source tiles.
    U invalid=0,bits=0;
    #pragma unroll
    for(int j=1;j<8;j++){
        U diff=hi[j]-hi[j-1];
        invalid|=diff;
        bits|=diff<<(j-1);
    }
    if(invalid>1)tag=255;
#else
    // Pivot is the first position in the following tile, or zero
    // when all values share a tile. Tag 255 would require tile 32.
    U flags=0,invalid=0;
    #pragma unroll
    for(int j=1;j<8;j++){
        U diff=hi[j]-hi[0];
        invalid|=diff;
        flags|=(diff&1u)<<(j-1);
    }
    U inv=127u^flags;
    U pivot=__popc(inv)+1;
    tag=(invalid>1 || (inv&(inv+1)))?255u:tag|((pivot&7u)<<5);
#endif
    Record r;
    r.a=(i[0]&1023)|((i[1]&1023)<<10)|((i[2]&1023)<<20)|((s.o&3)<<30);
    r.b=(i[3]&1023)|((i[4]&1023)<<10)|((i[5]&1023)<<20)|(((s.o>>2)&3)<<30);
    r.c=(i[6]&1023)|((i[7]&1023)<<10)|((s.o>>4)<<20)|(tag<<24);
    r.d=hi[0]|(hi[1]<<5)|(hi[2]<<10)|(hi[3]<<15)|(hi[4]<<20)|(hi[5]<<25)|(hi[6]<<30);
    r.e=(hi[6]>>2)|(hi[7]<<3);
#ifdef STEPS52
    if(tag!=255)r.e=bits;
#endif
    return r;
}
__device__ __forceinline__ Offsets decode(Record r){
    Offsets s;
    s.o=(r.a>>30)|((r.b>>30)<<2)|(((r.c>>20)&15)<<4);
    U tag=r.c>>24;
    #pragma unroll
    for(int j=0;j<8;j++){
        U low=((j<3?r.a:j<6?r.b:r.c)>>((j%3)*10))&1023;
        U h;
        if(tag==255){
            h=j<6?(r.d>>((j%6)*5))&31:j==6?(r.d>>30)|((r.e&7)<<2):r.e>>3;
        }else{
#ifdef STEPS52
            h=tag+__popc(r.e&((1u<<j)-1));
#else
            U split=tag>>5;
            h=(tag&31)+U(split && j>=split);
#endif
        }
        s.i[j]=low|(h<<10);
    }
    return s;
}
__device__ __forceinline__ void write(Buffers b,U q,Offsets s){
    auto r=encode(s);
    auto base=reinterpret_cast<U*>(b.ids);
    reinterpret_cast<uint2*>(base)[q]=make_uint2(r.a,r.b);
    base[2*N+q]=r.c;
#ifdef STEPS52
    b.owner[q]=r.e;
#endif
    if((r.c>>24)==255){
        base[3*N+q]=r.d;
#ifndef STEPS52
        b.owner[q]=r.e;
#endif
    }
}
__device__ __forceinline__ Offsets read(Buffers b,U q){
    auto base=reinterpret_cast<const U*>(b.ids);
    uint2 v=reinterpret_cast<const uint2*>(base)[q];
    Record r{v.x,v.y,base[2*N+q],0,0};
#ifdef STEPS52
    r.e=b.owner[q];
#endif
    if((r.c>>24)==255){
        r.d=base[3*N+q];
#ifndef STEPS52
        r.e=b.owner[q];
#endif
    }
    return decode(r);
}
}
