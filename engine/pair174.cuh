#pragma once
// Keep each ordinal's immutable natural ID in the original trim-16 input.
// Both endpoint keys travel together until the last partitioned V pass.
#if !defined(PAIRED) || !defined(MIX54) || !defined(NEXT66) || defined(BOTH79) || defined(XOR27) || defined(COUNT53) || defined(CARRY_END) || defined(WIDE26)
#error "CP174 requires the ordinary CP163 mixed chain"
#endif
namespace pair174 {
constexpr U begin=15,last=CHAIN_END-3;
constexpr U slots=1u<<13,escape=slots-1,table=slots*buckets;
constexpr U wideA=(arenaSplit-table)/2/buckets/STRIPE*STRIPE;
constexpr U wideB=scratch/2/buckets/STRIPE*STRIPE;
static_assert(LOCAL_THREADS==1024 && STRIPE==32 && lb==19 && buckets==8192);
static_assert(THROUGH35<=begin && (begin&1) && (last&1) && last>begin+1);
static_assert(table%32==0 && L(table)+2ull*wideA*buckets<=arenaSplit);
static_assert(2ull*wideB*buckets<=scratch && wideA>slots && wideB>slots);
static_assert(CP174>=1 && CP174<=escape);
constexpr U firstBytes=localBytes+slots*sizeof(U);
static_assert(firstBytes==96*1024);

// r=15 sees the original narrow A array. Since locate() orders stripes
// before buckets, locate(p,j) < table whenever j < slots. Save no copies.
__global__ void __launch_bounds__(LOCAL_THREADS)
start(Key k,const U* ids,const U* sizes,U stride,uint2* out,U* next,U* total,U* error){
    extern __shared__ U map[];
    U *cache=map+16384;
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride){if(!t)atomicExch(error,1u);return;}
    if(!n)return;
    for(U j=t;j<16384;j+=LOCAL_THREADS)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=LOCAL_THREADS){
        U id=ids[locate(p,j)],lo=ep(k,2ull*id+1,lm);
        if(j<slots)cache[j]=lo;
        mark(map,lo);
    }
    __syncthreads();
    U num=0;
    for(U j=t;j<n;j+=LOCAL_THREADS){
        U id=ids[locate(p,j)];
        U lo=j<slots?cache[j]:ep(k,2ull*id+1,lm);
        if(!pair_found(map,lo))continue;
        U other=ep(k,2ull*id,~0u),dest=other>>lb;
        U q=atomicAdd(next+dest,1u);
        if(q<wideB){
            // x is the full V endpoint or a raw ID. y is slot + low U.
            U token=j<CP174?j:escape;
            out[locate(dest,q)]=make_uint2(token==escape?id:((p<<lb)|lo),
                                           (token<<lb)|(other&lm));
        }else atomicExch(error,1u);
        ++num;
    }
    for(int d=16;d;d>>=1)num+=__shfl_down_sync(~0u,num,d);
    if(!(t&31)&&num)atomicAdd(total,num);
}

// The current high 13 bits are the bucket. y contains the other 19.
// Alternate endpoints without SipHash. Overflow IDs stay in escape mode.
template<bool finish>
__global__ void __launch_bounds__(LOCAL_THREADS)
move(Key k,U side,const uint2* in,const U* sizes,U stride,U* out,U* next,
     U limit,U* total,U* error,const U* anchor){
    extern __shared__ U map[];
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n>stride){if(!t)atomicExch(error,1u);return;}
    if(!n)return;
    for(U j=t;j<16384;j+=LOCAL_THREADS)map[j]=0;
    __syncthreads();
    for(U j=t;j<n;j+=LOCAL_THREADS)mark(map,in[locate(p,j)].y&lm);
    __syncthreads();
    U num=0;
#ifdef AUDIT_MAPS
    U direct=0;
#endif
    for(U j=t;j<n;j+=LOCAL_THREADS){
        uint2 item=in[locate(p,j)];
        U lo=item.y&lm,token=item.y>>lb;
        if(!pair_found(map,lo))continue;
        U other=token==escape?ep(k,2ull*item.x+(side^1u),~0u):item.x;
#ifdef AUDIT_MAPS
        // Check both reconstructed endpoints against the natural ID for every
        // survivor, including every escape. Only audit builds perform this work.
        U vbucket=side?p:(other>>lb);
        U raw=token==escape?item.x:anchor[locate(vbucket,token)];
        if(ep(k,2ull*raw+side,~0u)!=((p<<lb)|lo) ||
           ep(k,2ull*raw+(side^1u),~0u)!=other)atomicOr(error,32u);
        direct+=token!=escape;
#endif
        U dest=other>>lb,q=atomicAdd(next+dest,1u);
        if(q<limit){
            U pos=locate(dest,q);
            if constexpr(finish){
                // This final V pass is back in the original V bucket.
                out[pos]=token==escape?item.x:anchor[locate(p,token)];
            }else{
                U here=token==escape?item.x:((p<<lb)|lo);
                reinterpret_cast<uint2*>(out)[pos]=make_uint2(here,(token<<lb)|(other&lm));
            }
        }else atomicExch(error,1u);
        ++num;
    }
#ifdef AUDIT_MAPS
    for(int d=16;d;d>>=1)direct+=__shfl_down_sync(~0u,direct,d);
    if(!(t&31)&&direct)atomicAdd(total+CHAIN_END,direct);
#endif
    for(int d=16;d;d>>=1)num+=__shfl_down_sync(~0u,num,d);
    if(!(t&31)&&num)atomicAdd(total,num);
}
}
