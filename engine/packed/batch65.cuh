#pragma once
#if PREFIX64!=2 || !defined(FOLD25) || !defined(FAST_ROUTE) || !defined(V_COMPACT) || !defined(UONLY58)
#error "Parallel hashing needs sum64 and compact V"
#endif
// The arrays are statically indexed. Finish the same round for all
// messages before continuing, so the compiler can schedule across chains.
template<int N> __device__ __forceinline__ void batch65(Block64 x,const U (&off)[N],U mask,U (&out)[N]){
    using namespace fast_ep_detail;
    L a[N],b[N],c[N],d[N];
    #pragma unroll
    for(int j=0;j<N;j++){
        U delta=off[j]<<1;
#if defined(EP83) && EP83==1
        const U v=(U(x.z)&65535u)^delta;
        c[j]=x.cb+v;
        d[j]=x.r^(delta<<16)^(x.c+v);
        a[j]=x.a+d[j];
        b[j]=x.b17^c[j];
#else
        c[j]=x.c+L((U(x.z)&65535u)^delta);
        d[j]=x.r^(delta<<16)^c[j];
        a[j]=x.a+d[j];
        c[j]+=x.b;
        b[j]=rot<17>(x.b)^c[j];
#endif
        d[j]=rot<21>(d[j])^a[j];
        c[j]=rot<32>(c[j]);
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        #pragma unroll
        for(int j=0;j<N;j++){
            middle(a[j],b[j],c[j],d[j]);
            if(!r){a[j]^=x.m^(off[j]<<1);c[j]^=255ull;}
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        a[j]+=b[j];
        c[j]+=d[j];
        b[j]=rot<13>(b[j])^a[j];
        U tail=__funnelshift_l(U(d[j]),U(d[j]>>32),5)^low_rot<21>(c[j]);
        c[j]+=b[j];
        out[j]=(low_rot<17>(b[j])^tail^U(c[j])^U(c[j]>>32))&mask;
    }
}
