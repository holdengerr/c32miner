// Included in tiled only. Preserve the entire U ID plane while repeatedly
// recycling a smaller endpoint plane. V and its later seed layout are unchanged.
#if CACHE41!=3 || !defined(EXPAND42) || !defined(DELAY42) || FUSEU41!=16 || CLEAR78!=3 || !defined(ROUTE_V1) || !defined(ID_ONLY) || defined(AGAIN45) || defined(INTER52) || defined(SPLIT52) || defined(CODE52) || defined(SIX71) || defined(SPLIT70) || defined(STRIPE37) || defined(JOIN38) || defined(FLAT76) || defined(QUEUE94) || defined(CP102)
#error "CP109 requires the normal wait84 Ada layout"
#endif
namespace tape109 {
constexpr U slabs=512,bins=256,span=1u<<23,cap=4480,window=CP109,hot=16;
constexpr U cells=slabs*bins;
constexpr L perSlab=L(bins)*cap, idPackets=slabs*perSlab, epPackets=window*perSlab;
constexpr L bytes=16*idPackets+24*epPackets+4*(cells+1);
static_assert(window>0 && window<=slabs && window%hot==0);
static_assert(bytes<=Saved41<1>::space42 && cap%32==0 && idPackets<(1ull<<32));
static_assert(sizeof(uint4)==16 && sizeof(uint2)==8 && suffix41::offsetBits==15);
#ifdef CP120
#include "upair120.cuh"
#endif
#ifdef CP131
#include "early131.cuh"
#endif

// Eight adjacent threads reconstruct one full packet. The top two bits
// of each packed pair encode a quarter of the 8-bit owner. Only repetitions
// of ID zero within the packet are padding, never mere endpoint equality.
__global__ void replay(Key key,const U* counts,const uint4* ids,const U* map,U* out,U first){
    U slab=first+blockIdx.y,cell=slab*bins+blockIdx.z;
    U q=blockIdx.x*32+(threadIdx.x>>3);
    if(q>=counts[cell])return; // all counts verified before replay
    uint4 x=ids[cell*cap+q];
    U slot=threadIdx.x&7;
    U pair=slot<4?(slot<2?x.x:x.y):(slot<6?x.z:x.w);
    U off=(pair>>(15*(slot&1u)))&32767u;
    if(slot && off==(x.x&32767u))return;
    U owner=(x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
    U id=(slab<<23)|(owner<<15)|off;
    U ep=hash_ep<0>(key,id,~0u);
    if(!(map[ep>>5]&(1u<<(ep&31))))atomicAnd(out+(id>>5),~(1u<<(id&31)));
}

#include "../window182.cuh"
inline void run(Key key,uint4* data,U* map,U* out,cudaEvent_t* e){
    uint4* e0=data+idPackets;
    uint2* e1=reinterpret_cast<uint2*>(e0+epPackets);
    U* counts=reinterpret_cast<U*>(e1+epPackets);
    U* fail=counts+cells;
#ifdef CP131
    auto known=reinterpret_cast<unsigned char*>(fail+1);
#endif
    CU(cudaMemset(counts,0,4*(cells+1)));
    CU(cudaMemset(map,0,1ull<<29));
    window182::batch<0,256>(key,data,map,counts,fail,known,e);
    window182::batch<256,160>(key,data,map,counts,fail,known,e);
    window182::batch<416,96>(key,data,map,counts,fail,known,e);
    U failed=0;
    CU(cudaMemcpy(&failed,fail,sizeof(U),cudaMemcpyDeviceToHost));
    if(failed){fprintf(stderr,"CP109 U packet capacity exceeded\n");exit(3);}
    CU(cudaEventRecord(e[1]));
    CU(cudaMemset(out,255,1ull<<29));
    constexpr U retained=slabs-window;
    suffix41::Buffers last{e0,data+retained*perSlab,e1,nullptr,nullptr};
    for(U j=0;j<window;j+=hot)
        suffix41::visit<true><<<dim3((cap+255)/256,hot,bins),256>>>(
            0,24,counts+retained*bins,last,cap,map,j,span,out+retained*(span/32));
    CU(cudaGetLastError());
#ifdef TIME77
    static cudaEvent_t cut{};
    if(!cut)CU(cudaEventCreate(&cut));
    CU(cudaEventRecord(cut));
#endif
    for(U first=0;first<retained;first+=hot){
#if defined(CP131) && !defined(FORCE131_REPLAY)
        if(first>=early131::start){
            early131::filter<<<dim3(cap/32,hot,bins),256>>>(key,counts,data,map,out,first,known);
            continue;
        }
#endif
        replay<<<dim3(cap/32,hot,bins),256>>>(key,counts,data,map,out,first);
    }
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[2]));
#ifdef TIME77
    CU(cudaEventSynchronize(e[2]));
    CU(cudaEventElapsedTime(&prefix77[0],e[1],cut));
    prefix77[1]=0; // no second routing pass
    CU(cudaEventElapsedTime(&prefix77[2],cut,e[2]));
#endif
}
}
