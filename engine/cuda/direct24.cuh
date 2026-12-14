#pragma once
// Exact open addressing for late trims. Distinguish a free slot from group
// zero using the nonzero pair of parity flags. No deletions within a trim.
namespace direct24 {
using Word=unsigned long long;
__global__ void build(Key key,U side,U n,const U* src,Word* table,U mask,uint2* log){
    U j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    U id=src[j],x=ep(key,2ull*id+side,~0u),group=x>>1;
    Word tag=Word(group)<<2,bit=1ull<<(x&1);
    U h=group&mask;
    // More slots than records. At least one slot remains empty at all times.
    for(;;h=(h+1)&mask){
        Word old=atomicCAS(table+h,0ull,tag|bit);
        if(!old)break;
        if((old>>2)==group){
            if(!(old&bit))atomicOr(table+h,bit);
            break;
        }
    }
    log[j]=make_uint2(id,h);
}
__global__ void collect(U n,const Word* table,const uint2* log,U* dst,U* count){
    U j=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    uint2 row=j<n?log[j]:make_uint2(0,0);
    bool keep=j<n && (table[row.y]&3)==3;
    U flags=__ballot_sync(~0u,keep);
    if(flags){
        U pos=lane==0?atomicAdd(count,__popc(flags)):0;
        pos=__shfl_sync(~0u,pos,0);
        if(keep)dst[pos+__popc(flags&((1u<<lane)-1))]=row.x;
    }
}
inline void run(Key k,U side,U n,U* a,U* b,U* count){
    static_assert(LATE_LIMIT<=20000000u);
    U slots=2;
    while(slots<2*n)slots<<=1;
    // At most 2*(2^26+20M) words in b. a can be overwritten after build.
    auto table=reinterpret_cast<Word*>(b);
    auto log=reinterpret_cast<uint2*>(table+slots);
    CK(cudaMemset(table,0,sizeof(Word)*slots));
    build<<<(n+255)/256,256>>>(k,side,n,a,table,slots-1,log);
    CK(cudaGetLastError());
    collect<<<(n+255)/256,256>>>(n,table,log,a,count);
}
}
