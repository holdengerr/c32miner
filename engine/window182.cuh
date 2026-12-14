#pragma once
// Inside tiled::tape109. The moving e0/e1 arrays borrow future ID space.
// Counts, failure word, early masks, callback events and final endpoint
// pointers stay at their CP131 addresses.
namespace window182 {
static_assert(window==96 && slabs==512 && bins==256 && hot==16);
static_assert(early131::start==128 && early131::end==416 && CP131==2);
constexpr L boundary=16*idPackets+24*epPackets;
constexpr L used(U first,U n){
    return (16ull*(first+n)+24ull*n)*perSlab;
}
static_assert(used(0,256)<=boundary && used(256,160)==boundary && used(416,96)==boundary);
static_assert(perSlab*256<(1ull<<32) && perSlab%32==0);

// One launch per 16 bins. Traverse both halves of the first window before
// moving on. Keep the non-returning OR for unmasked slabs 0 through 127.
__global__ void initial(U bin0,const U* counts,suffix41::Buffers b,U* map,unsigned char* known){
    U bin=bin0+blockIdx.z,cell=blockIdx.y*bins+bin;
    U q=blockIdx.x*256+threadIdx.x;
    if(q>=min(cap,counts[cell]))return;
    U idx=cell*cap+q;
    uint4 a=b.e0[idx];uint2 c=b.e1[idx];
    U low[8]={a.x,(a.x>>24)|(a.y<<8),(a.y>>16)|(a.z<<16),a.z>>8,
              a.w,(a.w>>24)|(c.x<<8),(c.x>>16)|(c.y<<16),c.y>>8};
    if(blockIdx.y<early131::start){
        #pragma unroll
        for(U j=0;j<8;j++){
            U x=low[j]&0xffffffu;
            if(!j || x!=(a.x&0xffffffu))
                mark_partner(map,(bin<<24)|x);
        }
        return;
    }
    U hits=0;
    #pragma unroll
    for(U j=0;j<8;j++){
        U x=low[j]&0xffffffu;
        if(!j || x!=(a.x&0xffffffu)){
            U before=atomicOr(map+((bin<<19)|(x>>5)),1u<<((x&31u)^1u));
            hits|=((before>>(x&31u))&1u)<<j;
        }
    }
    known[idx-early131::start*perSlab]=static_cast<unsigned char>(hits);
}

template<U first,U n>
inline void batch(Key key,uint4* data,U* map,U* counts,U* fail,unsigned char* known,cudaEvent_t* e){
    static_assert(first%hot==0 && n%hot==0 && first+n<=slabs && used(first,n)<=boundary);
    auto* local=counts+first*bins;
    auto* ep0=data+(first+n)*perSlab;
    auto* ep1=reinterpret_cast<uint2*>(ep0+n*perSlab);
    suffix41::Buffers b{ep0,data+first*perSlab,ep1,nullptr,nullptr};
    for(U j=0;j<n;j+=hot)
        upair120::route<<<dim3(256,hot),256>>>(key,j,first,local,b,fail);
    CU(cudaGetLastError());
    if constexpr(first+n==slabs)CU(cudaEventRecord(e[0]));
    for(U p=0;p<bins;p+=16){
        dim3 grid((cap+255)/256,n,16);
        if constexpr(first==0)
            initial<<<grid,256>>>(p,local,b,map,known);
        else if constexpr(first==256)
            early131::mark<<<grid,256>>>(p,local,b,map,known+(first-early131::start)*perSlab);
        else
            suffix41::visit<false><<<grid,256>>>(p,24,local,b,cap,map);
    }
    CU(cudaGetLastError());
}
}
