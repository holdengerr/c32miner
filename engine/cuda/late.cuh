#pragma once
// Exact late half-round. Inputs a[0:n], output a[0:*count]. b is uint2
// scratch on an eight-byte boundary, sizes has 65536 entries. Caller clears
// count per round and checks its sticky overflowed flag after the graph.
// For C32 only. Include after hybrid.cu, before persistent's Engine.
#ifndef LATE_LOG
#define LATE_LOG 11
#endif
#ifndef LATE_THREADS
#define LATE_THREADS 256
#endif
#ifndef LATE_MEAN
#define LATE_MEAN (5u * (1u << LATE_LOG) / 8u)
#endif
#ifndef LATE_STRIPE
#define LATE_STRIPE 16
#endif
namespace late32 {
constexpr U slots=1u<<LATE_LOG, threads=LATE_THREADS, iters=slots/threads;
constexpr U target=LATE_MEAN, stripe=LATE_STRIPE;
static_assert(LATE_LOG>=9 && LATE_LOG<=13 && threads<=1024 && threads>=32);
static_assert(slots%threads==0 && threads%32==0 && stripe>0 && (stripe&(stripe-1))==0 && slots%stripe==0);
static_assert(target>0 && target<slots);
static_assert(2ull*slots*65536<=1360000000ull);
__device__ __forceinline__ U address(U p,U j,U fan){
    return ((j/stripe)*fan+p)*stripe+j%stripe;
}
__global__ void route_ids(Key key,U side,U n,U shift,U fan,const U* ids,
                          uint2* records,U* sizes,U* error){
    U j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    U i=ids[j], x=ep(key,2ull*i+side,~0u), p=x>>shift;
    U pos=atomicAdd(sizes+p,1u);
    if(pos>=slots){atomicExch(error,1u);return;}
    records[address(p,pos,fan)]=make_uint2(i,x);
}

// Fan >= 2, so bit 31 is implicit within a CTA. Store bits 1..30
// left-shifted once, plus the two parity marks. Even group zero gets
// a nonzero word. Keys never change, only the two parity bits grow.
// Linear probing resolves every collision with full-key comparison.
__device__ __forceinline__ U insert(U* table,U x){
    U key=(x&0x7ffffffeu)<<1;
    U flag=1u<<(x&1u), h=(x>>1)&(slots-1);
    // Each CTA has n<=slots records. At most n-1 other threads
    // can have established distinct keys, so every probe terminates.
    for(;;){
        U old=atomicCAS(table+h,0u,key|flag);
        if(old==0)return h;
        if((old&~3u)==key){
            if(!(old&flag))atomicOr(table+h,flag);
            return h;
        }
        h=(h+1)&(slots-1);
    }
}

// One register-resident natural ID and slot per item. All duplicates
// survive if both parity bits were observed, even for parallel edges.
__global__ void qualify(const uint2* records,const U* sizes,U* out,U* count){
    __shared__ U table[slots];
    U p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n==0||n>slots)return;
    U ids[iters],loc[iters];
    #pragma unroll
    for(int r=0;r<int(iters);++r)table[t+r*threads]=0;
    __syncthreads();
    #pragma unroll
    for(int r=0;r<int(iters);++r){
        U j=t+r*threads;
        ids[r]=loc[r]=0;
        if(j<n){
            uint2 e=records[address(p,j,gridDim.x)];
            ids[r]=e.x;
            loc[r]=insert(table,e.y);
        }
    }
    __syncthreads();
    U lane=t&31u;
    #pragma unroll
    for(int r=0;r<int(iters);++r){
        U j=t+r*threads;
        if((j&~31u)<n){
            bool keep=j<n && (table[loc[r]]&3u)==3u;
            U flags=__ballot_sync(~0u,keep);
            if(flags){
                U start=lane==0?atomicAdd(count,__popc(flags)):0;
                start=__shfl_sync(~0u,start,0);
                if(keep)out[start+__popc(flags&((1u<<lane)-1))]=ids[r];
            }
        }
    }
}
}
inline void late(Key k,U side,U n,U* a,U* b,U* count,U* overflowed,U* sizes){
    if(!n)return;
    U fan=2,shift=31;
    while(fan<65536 && n>fan*late32::target){fan*=2;--shift;}
    CK(cudaMemset(sizes,0,fan*sizeof(U)));
    auto records=reinterpret_cast<uint2*>(b);
    late32::route_ids<<<(n+255)/256,256>>>(k,side,n,shift,fan,a,records,sizes,overflowed);
    CK(cudaGetLastError());
    late32::qualify<<<fan,late32::threads>>>(records,sizes,a,count);
    CK(cudaGetLastError());
}
