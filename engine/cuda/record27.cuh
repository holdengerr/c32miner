#pragma once
// Seven prefix-specific boundaries supply the missing three ID bits.
static_assert(lb==19 && buckets==8192 && 8*buckets==65536);
static_assert(SEED_CHUNK_LOG<=24 && STRIPE%2==0);
#if defined(REUSE26) || !defined(WIDE26)
#error "PACK27 needs WIDE26 and original packet arena"
#endif
namespace record27 {
struct Parts{U first,second;};
__device__ __forceinline__ Parts offsets(U pos,U limit){
#ifdef TILE27
    U lane=pos%STRIPE,start=pos-lane;
    return {start+start/2+lane,start*3u+STRIPE*2u+lane};
#else
    return {pos,2u*limit+pos};
#endif
}
__device__ __forceinline__ void put(U* b,U pos,U limit,U id,U x){
    Parts o=offsets(pos,limit);
    b[o.first]=(id<<19)|(x&lm);
    reinterpret_cast<unsigned short*>(b)[o.second]=static_cast<unsigned short>(id>>13);
}
__device__ __forceinline__ U low(const U* b,U pos,U limit){
    return b[offsets(pos,limit).first]&lm;
}
__device__ __forceinline__ uint2 get(const U* b,U pos,U limit,U j,const U (&cuts)[7]){
    Parts o=offsets(pos,limit);
    U item=b[o.first],mid=reinterpret_cast<const unsigned short*>(b)[o.second];
    U high=0;
    #pragma unroll
    for(int i=0;i<7;i++)high+=j>=cuts[i];
    return make_uint2((high<<29)|(mid<<13)|(item>>19),item&lm);
}
}
