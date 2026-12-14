#pragma once
// Include after U, L and Key. C32 only: the digest is truncated to bits
// 0..31. All internal sums are unsigned modulo 2^64. The four key words
// already are the SipHash initialization state, not raw key bytes.
namespace fast_ep_detail {
template<int Bits>
__device__ __forceinline__ U low_rot(L x){
    static_assert(Bits>0 && Bits<32);
    return __funnelshift_l(U(x>>32),U(x),Bits);
}
template<int Bits>
__device__ __forceinline__ L rot(L x){
    if constexpr(Bits==32){
        return (x>>32)|(x<<32);
    }else{
#ifdef PERM49
        if constexpr(Bits==16){
            const U lo=U(x),hi=U(x>>32);
            return L(__byte_perm(lo,hi,0x1076))|(L(__byte_perm(lo,hi,0x5432))<<32);
        }
#endif
#ifdef FAST_EP_NATIVE
        return (x<<Bits)|(x>>(64-Bits));
#else
        const U lo=low_rot<Bits>(x);
        const U hi=__funnelshift_l(U(x),U(x>>32),Bits);
        return L(lo)|(L(hi)<<32);
#endif
    }
}
__device__ __forceinline__ void middle(L& a,L& b,L& c,L& d){
    a+=b;
    c+=d;
    b=rot<13>(b)^a;
    d=rot<16>(d)^c;
    a=rot<32>(a)+d;
    c+=b;
    b=rot<17>(b)^c;
    d=rot<21>(d)^a;
    c=rot<32>(c);
}
}

// First half of the initial a/b lane depends only on the graph key.
// When the caller controls a loop, fast_ep_prepare can be hoisted manually.
#ifdef HEAD49
struct FastEpState { L a32, b17, c, d, cb; };
#else
struct FastEpState { L a32, b13, c, d; };
#endif
#ifdef CONST49
// Only the persistent single-graph-per-device engines bind this symbol.
// Refresh both devices for peer routing and each sparse worker separately.
#ifndef BIND49
#error "Constant preparation requires explicit one-graph device binding"
#endif
__constant__ FastEpState state49;
template<class K> inline cudaError_t bind49(K k){
    L ab=k.a+k.b,b13=((k.b<<13)|(k.b>>51))^ab;
#ifdef HEAD49
    FastEpState prepared{(ab<<32)|(ab>>32),(b13<<17)|(b13>>47),k.c,k.d,k.c+b13};
#else
    FastEpState prepared{(ab<<32)|(ab>>32),b13,k.c,k.d};
#endif
    return cudaMemcpyToSymbol(state49,&prepared,sizeof(prepared));
}
#endif
template<class K> __device__ __forceinline__ FastEpState fast_ep_prepare(K k){
#ifdef CONST49
    return state49;
#else
    using namespace fast_ep_detail;
    const L ab=k.a+k.b;
#ifdef HEAD49
    const L b13=rot<13>(k.b)^ab;
    return {rot<32>(ab),rot<17>(b13),k.c,k.d,k.c+b13};
#else
    return {rot<32>(ab),rot<13>(k.b)^ab,k.c,k.d};
#endif
#endif
}
__device__ __forceinline__ U end64(L a,L b,L c,L d,L m,U mask){
    using namespace fast_ep_detail;
    d=rot<21>(d)^a;
    c=rot<32>(c);
    middle(a,b,c,d);
    a^=m;
    c^=255ull;
    #pragma unroll
    for(int r=0;r<3;++r)middle(a,b,c,d);

    // Final SipRound. If A,B,C,D denote the values immediately before
    // B=rot17(B)^C, D=rot21(D)^A, C=rot32(C), A cancels from the XOR.
    // Therefore the final A addition is unnecessary, and only the low
    // halves of the two final rotates contribute to a C32 endpoint.
    a+=b;
    c+=d;
    b=rot<13>(b)^a;
#ifdef FOLD25
    // rot21(rot16(d) XOR c) = rot37(d) XOR rot21(c).
    // Only its low word is needed. Compute before c changes.
    U tailD=__funnelshift_l(U(d),U(d>>32),5)^low_rot<21>(c);
    c+=b;
    return (low_rot<17>(b)^tailD^U(c)^U(c>>32))&mask;
#else
    d=rot<16>(d)^c;
    c+=b;
    return (low_rot<17>(b)^low_rot<21>(d)^U(c)^U(c>>32))&mask;
#endif
}
#if defined(PREFIX64) || defined(SEED64)
#ifdef HEAD49
#error "Block precomputation needs the ordinary b13 state"
#endif
#ifdef EP83
#if (EP83!=1 && EP83!=2) || PREFIX64!=2
#error "EP83 requires PREFIX64=2"
#endif
// Keep both invariant C bases. The variable operand is identical for
// both additions, so neither lane must wait for the other's carry.
struct Block64 { L m,z,r,c,a,b17,cb,b; };
#else
struct Block64 { L m,z,r,c,a,b; };
#endif
template<int kind,class K>
__device__ __forceinline__ Block64 prepare64(K k,L m){
    static_assert(kind==1 || kind==2);
    using namespace fast_ep_detail;
    FastEpState x=fast_ep_prepare(k);
    L z=x.d^m;
    // m is the side plus twice the first ID in an aligned group.
#ifdef EP83
    const L c=x.c+(kind==2?(z&~65535ull):0ull);
    return {m,z,rot<16>(z),c,x.a32,rot<17>(x.b13),c+x.b13,x.b13};
#else
    return {m,z,rot<16>(z),x.c+(kind==2?(z&~65535ull):0ull),x.a32,x.b13};
#endif
}
template<int kind>
__device__ __forceinline__ U block64(Block64 x,U offset,U mask){
    using namespace fast_ep_detail;
    U delta=offset<<1;
    // delta occupies only bits 1..15, so rotating left 16 cannot wrap.
#ifdef EP83
    const L v=kind==2?L((U(x.z)&65535u)^delta):(x.z^delta);
    L c=x.cb+v;
    L d=x.r^(delta<<16)^(x.c+v);
    L a=x.a+d;
    L b=x.b17^c;
#else
    L c=x.c+(kind==2?L((U(x.z)&65535u)^delta):(x.z^delta));
    L d=x.r^(delta<<16)^c;
    L a=x.a+d;
    c+=x.b;
    L b=rot<17>(x.b)^c;
#endif
    return end64(a,b,c,d,x.m^delta,mask);
}
#endif
__device__ __forceinline__ U fast_message(FastEpState init,L m,U mask){
    using namespace fast_ep_detail;

#ifdef HEAD49
    // First C lane can be computed independently of the D lane since
    // (C+z)+b13 == (C+b13)+z modulo 2^64.
    const L z=init.d^m;
    L c=init.cb+z;
    L d=rot<16>(z)^(init.c+z);
    L a=init.a32+d;
    L b=init.b17^c;
#else
    L d=init.d^m;
    L c=init.c+d;
    d=rot<16>(d)^c;
    L a=init.a32+d;
    c+=init.b13;
    L b=rot<17>(init.b13)^c;
#endif
    return end64(a,b,c,d,m,mask);
}
template<int side>
__device__ __forceinline__ U fast_ep_prepared(FastEpState init,U i,U mask){
    static_assert(side==0 || side==1);
    return fast_message(init,(L(i)<<1)|L(side),mask);
}
template<int side,class K>
__device__ __forceinline__ U fast_ep(K k,U i,U mask){
    return fast_ep_prepared<side>(fast_ep_prepare(k),i,mask);
}
