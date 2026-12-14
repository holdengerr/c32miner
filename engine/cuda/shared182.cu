extern "C" void* slots115();
#define BIND49
#if defined(NEXT66) && (!defined(MIX54) || defined(AUDIT42))
#error "NEXT66 requires MIX54 and uses AUDIT_MAPS for validation"
#endif
#ifdef WORK48
#include <fstream>
#endif
#include <type_traits>
// Persistent C32 trimmer. Reuse one arena across mutually exclusive stages.
#define HYBRID_LIBRARY
#define USE_REPLAY
#define USE_ORDERED
#ifndef STAGE_PASSES
#define STAGE_PASSES 2
#endif
#include "hybrid.cu"
#ifdef USE_LATE
#include "late.cuh"
#ifndef LATE_LIMIT
#define LATE_LIMIT 20000000u
#endif
#ifdef DIRECT24
#include "direct24.cuh"
#endif
#endif
#if defined(CACHE_FROM)
#include "chain.cuh"
#define chain_forward cached_forward
#include "chain_fast.cuh"
#undef chain_forward
static_assert(CACHE_FROM>=2 && CACHE_FROM<CHAIN_END-2);
static_assert(CHAIN_CACHE>0);
#ifdef CACHE_TAIL
static_assert(CACHE_TAIL>=1 && CACHE_TAIL<CHAIN_CACHE);
static_assert(TAIL_FROM>CACHE_FROM && TAIL_FROM<CHAIN_END-2);
#endif
#ifdef EXTRA_FROM
static_assert(CACHE_EXTRA>0 && EXTRA_FROM>=CACHE_FROM && EXTRA_UNTIL>EXTRA_FROM && EXTRA_UNTIL<=TAIL_FROM);
#endif
#elif defined(USE_CHAIN) && defined(CHAIN_CACHE)
#include "chain_fast.cuh"
#elif defined(CHAIN_WARP)
#include "chain_warp.cuh"
#elif defined(CHAIN_CHUNK)
#include "chain_chunk.cuh"
#elif defined(USE_CHAIN)
#include "chain.cuh"
#endif
#ifdef FUSED_SEED
#if !defined(USE_CHAIN) || defined(DIRECT_IDS) || !(defined(CACHE_STAGE) || defined(PAIRED))
#error "FUSED_SEED requires separate V storage and chaining"
#endif
#endif
#include <iostream>
#ifdef BOTH79
#include "both79.cuh"
#endif
#include <sstream>
#ifdef PEER_STAGE
#include "peers.cuh"
#endif
#if defined(SPARSE_V2) || defined(EARLY_WIDE)
#include "sparse_v2.cuh"
#elif defined(USE_ALTERNATE)
#include "alternate.cuh"
#endif
constexpr L edges=1ull<<32;
constexpr U words=edges/32;
#if !defined(BAND_STAGE) && !defined(CACHE_STAGE)
constexpr U cap=U((edges>>12)*CAP_PCT/100/STAGE_PASSES+16);
#endif
constexpr U maxActive=1300000000, chunk=1<<26;
#ifdef EARLY36
#if !defined(PAIRED) || !defined(FUSED_SEED) || defined(SPLIT_SEED) || defined(WIDE26) || defined(DIRECT28) || defined(CARRY_END) || BRIDGE35!=3 || !defined(THROUGH35) || !defined(REPLAY33)
#error "EARLY36 requires local V1 and shared-local endpoint carry"
#endif
constexpr U scratch=1340000000u;
#elif defined(PAIRED) && GROUP_BITS==16
// Extra bucket headroom for the same ten-sigma stride at 65536 groups.
// The paired arena capacity assertion covers this increase.
constexpr U scratch=1400000000;
#else
constexpr U scratch=1360000000;
#endif
#ifdef FUSED_SEED
#include "seed.cuh"
#ifdef DIRECT28
#include "direct28.cuh"
#endif
#endif
#if defined(CARRY_END)
#if !defined(PAIRED) || !defined(FUSED_SEED) || defined(AUDIT_MAPS)
#error "carry needs paired fused seeding without the legacy audit reader"
#endif
#include "carry.cuh"
#ifndef CARRY_BEGIN
#define CARRY_BEGIN 2
#endif
static_assert(CARRY_BEGIN>=2 && CARRY_END>CARRY_BEGIN && CARRY_END<=CHAIN_END-3);
#ifdef PACK50
constexpr U arenaSplit=maxActive;
#else
constexpr U arenaSplit=CARRY_BEGIN==2?1590000000u:maxActive;
#endif
#else
#ifdef EARLY36
constexpr U arenaSplit=1590000000u;
#elif defined(WIDE26)
constexpr U arenaSplit=805306368u;
#else
constexpr U arenaSplit=maxActive;
#endif
#endif
#ifdef FOUR60
#if !defined(EXTRA_PACK) || CACHE_EXTRA!=12 || BRIDGE35!=3 || defined(EARLY36)
#error "FOUR60 needs the packed Volta replay bridge"
#endif
#ifndef REG60
#define REG60 REG33
#endif
static_assert(REG60>=1 && REG60<=REG33);
constexpr unsigned slots60=12,extra60=32768;
#else
#if defined(BRIDGE35)
#define REG60 REG33
#endif
constexpr unsigned slots60=0,extra60=0;
#endif
constexpr U blockRecords=1<<20;
#ifdef CACHE_STAGE
#if defined(DIRECT_IDS) || defined(BAND_STAGE) || defined(PEER_STAGE) || defined(EARLY_WIDE)
#error "cache stage needs its own bitmap arena"
#endif
constexpr L packets=65536ull*MAX_CAP,cacheBytes=packets*42;
static_assert(cacheBytes>=4ull*(maxActive+scratch) && cacheBytes%16==0);
#elif defined(BAND_STAGE)
constexpr U expected=edges/(65536*BANDS*8);
constexpr U bandCap=expected+expected/20+48;
constexpr L bandData=48ull*65536*bandCap;
#ifdef BAND_DIRECT
constexpr U vcap=tiled::direct_cap(expected);
constexpr L vData=4ull*maxActive+48ull*65536*vcap;
#define DIRECT_IDS
#else
constexpr L vData=0;
#endif
constexpr L workBytes=std::max(std::max(bandData,vData),4ull*(maxActive+scratch));
static_assert(workBytes%16==0);
#else
constexpr L stageBytes=48ull*256*cap;
static_assert(STAGE_PASSES>=2 && stageBytes+3ull*words*4 <= 4ull*(maxActive+scratch));
static_assert(stageBytes+2ull*words*4 >= maxActive*4ull || STAGE_PASSES==4);
#endif
static_assert(buckets<=65536);
#if defined(PROBE75) && (!defined(ROUTE_V1) || !defined(CACHE41) || defined(SOLO74) || defined(PAIRED))
#error "PROBE75 requires unmetered single-card routed suffix"
#endif
#if defined(ROUTE_V1) && (defined(PAIR_PROBE) || defined(PEER_STAGE) || defined(COMPACT_ROUTE))
#error "V1 routing requires a chained split solve"
#endif
#if defined(USE_CHAIN) && defined(PEER_STAGE)
#error "chaining requires a local arena"
#endif
#if defined(EARLY_WIDE) && (defined(ROUTE_V1) || defined(PEER_STAGE))
#error "wide scratch cannot share this layout"
#endif
#ifdef ROUTE_V1
static_assert((GROUP_BITS==14 || GROUP_BITS==13) && STRIPE==32 && tiled::routeGroups==buckets);
#if !defined(DIRECT_IDS) || !defined(SPLIT_GATHER) || !defined(USE_CHAIN) || defined(BAND_STAGE)
#error "ROUTE_V1 requires direct split and chained trims"
#endif
#endif
#if defined(AUDIT_MAPS) || defined(AUDIT42)
#if defined(AUDIT42)
#if !defined(ROUTE_V1) || (defined(REPLAY33) && !defined(WINDOW48)) || defined(PAIRED)
#error "AUDIT42 uses the free split bitmap after V seeding"
#endif
#elif !defined(PAIRED) || !defined(FUSED_SEED) || defined(SPLIT_SEED)
#error "audit requires full local U and V bitmaps"
#endif
#include <fstream>
// Recreate a canonical bitmap from the actual chain outputs, independent
// of append order. The consumed V1 allocation is free after seeding.
__global__ void restore_bitmap(const U* src,const U* sizes,U stride,U* bitmap,U width=1,U prefix=0){
    U p=blockIdx.x,n=sizes[p];
    if(n>stride)return;
    for(U j=threadIdx.x;j<n;j+=blockDim.x){
        U at=locate(p,j);
        U i=src[j<prefix?2*at:prefix*buckets+width*at];
        atomicOr(bitmap+(i>>5),1u<<(i&31));
    }
}
static void dump_bitmap(const std::string& path,const U* bitmap){
    std::ofstream out(path,std::ios::binary);
    std::vector<U> buf(1<<20);
    for(L i=0;i<(1ull<<27);i+=buf.size()){
        CK(cudaMemcpy(buf.data(),bitmap+i,buf.size()*4,cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char*>(buf.data()),buf.size()*4);
    }
    out.close();
    if(!out)throw std::runtime_error("bitmap output failure");
}
#endif
#ifdef GROUP43
#if !defined(AUDIT42) || GROUP_BITS!=13 || STRIPE!=32
#error "GROUP43 needs the RTX bitmap audit with 32-ID stripes"
#endif
// Measure the actual V destinations of every consecutive warp of seed IDs.
// Count both distinct high bytes and distinct trim-4 bucket indices.
__global__ void distribution43(Key k,const U *src,const U *sizes,U stride,U *stats){
    U p=blockIdx.x,n=sizes[p],t=threadIdx.x,lane=t&31;
    if(n>stride)return;
    U unique8=0,unique13=0,warps=0;
    for(U j=t;(j&~31u)<n;j+=blockDim.x){
        // A partial final warp must still have every active lane participate.
        U mask=__ballot_sync(~0u,j<n);
        if(j<n){
            U x=ep(k,2ull*src[locate(p,j)]+1,~0u);
            U peers8=__match_any_sync(mask,x>>24);
            U peers13=__match_any_sync(mask,x>>19);
            unique8+=lane==U(__ffs(peers8)-1);
            unique13+=lane==U(__ffs(peers13)-1);
            warps+=lane==0;
        }
    }
    atomicAdd(stats,unique8);
    atomicAdd(stats+1,unique13);
    atomicAdd(stats+2,warps);
}
#endif
#ifdef SOLO74
#if defined(PAIRED) || !defined(ROUTE_V1) || !defined(CACHE41) || defined(PAIR_PROBE)
#error "SOLO74 requires the single-card suffix path"
#endif
#include <chrono>
#include "meter29.cuh"
#endif
struct Engine {
#ifdef SOLO74
    phase29::DeviceMeter<1> soloMeter;
#endif
#ifdef PEER_STAGE
    peer::Pair pair;
    static_assert(48ull*32768*peer::Pair::cap>=4ull*(scratch+maxActive));
#endif
    U *a,*b,*map,*u,*v,*sizes,*counter,*error;
#ifdef USE_CHAIN
    U *secondSizes,*chainCounts;
#if defined(CACHE_FROM) && (defined(AUDIT_MAPS) || defined(COUNT25))
#ifdef WORDCOUNT34
    static constexpr int chainPlanes=3;
#else
    static constexpr int chainPlanes=2;
#endif
#else
    static constexpr int chainPlanes=1;
#endif
#endif
    L *population;
    cudaEvent_t ev[10], cost114[3];
#ifdef PROFILE_CHAIN
    static_assert(CHAIN_END>=66);
    cudaEvent_t chainTicks[7];
#endif
#ifdef BAND_STAGE
    cudaEvent_t stages[8*BANDS];
    unsigned char *flags;
#endif
#if defined(USE_CHAIN) && defined(PROFILE_TRIM)
#error "choose chain or per-round profiling"
#endif
#ifdef PROFILE_TRIM
    cudaEvent_t profile[6];
#endif
#ifdef CACHE_STAGE
    tiled::Buffers packetsBuf;
    cudaEvent_t cacheEvents[3*(U_BANDS+V_BANDS)];
    U *packetSizes;
#endif
    Record* host;
#ifdef PAIRED
    std::string result;
    double pairTime=0;
#ifdef LOCAL_COUNTS
    L uTotal=0;
#ifdef SPLIT_SEED
    U *secondV=nullptr,boundary=0;
#endif
#endif
    explicit Engine(U* arena){
        a=arena;b=a+arenaSplit;
#ifndef LOCAL_COUNTS
        CK(cudaMalloc(&u,words*4));
#endif
#ifndef SPLIT_SEED
        CK(cudaMalloc(&v,words*4));
#endif
#else
    Engine(){
#endif
#ifdef PAIRED
        // The caller supplies a contiguous packet arena on each device.
#elif defined(PEER_STAGE)
        pair.init();
        a=reinterpret_cast<U*>(pair.g[0].data); b=a+maxActive;
        u=pair.g[0].map; v=pair.g[0].incoming;
#elif defined(CACHE_STAGE)
        CK(cudaMalloc(&a,cacheBytes+4ull*(2*words+words/256*MAP_CHUNK)));
        b=a+maxActive;
        auto *base=reinterpret_cast<unsigned char*>(a);
        packetsBuf={reinterpret_cast<uint4*>(base),reinterpret_cast<uint4*>(base+packets*16),
                    reinterpret_cast<uint2*>(base+packets*32),base+packets*40,base+packets*41};
        u=a+cacheBytes/4; v=u+words; map=v+words;
        CK(cudaMalloc(&packetSizes,4ull*tiled::cells*(U_BANDS+V_BANDS)));
        for(auto& e:cacheEvents)CK(cudaEventCreate(&e));
#elif defined(BAND_STAGE)
        // During the first pair keep map, live bitmaps and match flags outside
        // both packet storage and direct output. Then reuse the packet arena.
        constexpr L bytes=workBytes+4ull*(words/BANDS+2*words)+65536ull*bandCap;
#if defined(EARLY_WIDE)
        CK(cudaMalloc(&a,std::max<L>(bytes,4ull*(maxActive+L(sp2::scratch_words)))));
#else
        CK(cudaMalloc(&a,bytes));
#endif
        b=a+maxActive;
        map=a+workBytes/4; u=map+words/BANDS; v=u+words;
        flags=reinterpret_cast<unsigned char*>(v+words);
        for(auto& e:stages)CK(cudaEventCreate(&e));
#else
#if defined(ROUTE_V1)
#ifdef REPLAY33
        // The split gather has consumed both bitmap planes before sparse
        // replay. Keep the scratch area within these two reusable planes.
        static_assert(L(REPLAY33)*(std::max(maxActive,scratch)/buckets)<=words);
#ifdef BRIDGE35
        static_assert(BRIDGE35==3 && THROUGH35>=6);
#endif
#endif
#ifdef EXPAND42
        constexpr L arena42=tiled::Saved41<1>::space42;
        static_assert(arena42%16==0 && arena42>=4ull*(maxActive+scratch));
        CK(cudaMalloc(&a,arena42+8ull*words));
#else
        CK(cudaMalloc(&a,4ull*(maxActive+scratch+2ull*words)));
#endif
#elif defined(EARLY_WIDE)
        CK(cudaMalloc(&a,4ull*(maxActive+std::max(scratch,sp2::scratch_words))));
#else
        CK(cudaMalloc(&a,4ull*(maxActive+scratch)));
#endif
#ifdef CP118
        // IDs, counters and retained hit bytes stay live through V seeding.
        static_assert(tiled::v118::seedWords>=maxActive);
        static_assert((L(tiled::v118::seedWords)+scratch)*4<=arena42);
        b=a+tiled::v118::seedWords;
#else
        b=a+maxActive;
#endif
#ifdef ROUTE_V1
#ifdef EXPAND42
        map=a+arena42/4; u=map+words;
#else
        map=b+scratch; u=map+words;
#endif
#else
        map=a+stageBytes/4; u=map+words;
#endif
        v=b+scratch-words; // live through unpack into a
#endif
#if GROUP_BITS==13
#ifdef CACHE_FROM
        CK(cudaFuncSetAttribute(cached_forward<CHAIN_CACHE>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+extraBytes));
#ifdef EXTRA_FROM
#ifdef REPLAY33
#ifdef BRIDGE35
        CK(cudaFuncSetAttribute((cached_forward<REG60,slots60,true,BRIDGE35>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+extra60));
#ifdef THROUGH35
        CK(cudaFuncSetAttribute(consume35<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+chfast::fifoBytes53));
        CK(cudaFuncSetAttribute(consume35<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+chfast::fifoBytes53));
#ifdef BOTH79
        CK(cudaFuncSetAttribute((both79<true,false>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
        CK(cudaFuncSetAttribute((both79<false,false>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
        CK(cudaFuncSetAttribute((both79<false,true>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#else
        CK(cudaFuncSetAttribute(consume35,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#endif
        static_assert(REPLAY33>0 && END33>=3 && END33<=TAIL_FROM);
        CK(cudaFuncSetAttribute((cached_forward<REG33,0,true>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#ifdef EARLY48
        static_assert(EARLY48==6 || EARLY48==9);
        CK(cudaFuncSetAttribute((cached_forward<CHAIN_CACHE,EARLY48>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+EARLY48/3*2*LOCAL_THREADS*4));
#endif
        CK(cudaFuncSetAttribute((cached_forward<CHAIN_CACHE,0>),cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#ifdef CACHE_TAIL
        CK(cudaFuncSetAttribute(cached_forward<CACHE_TAIL>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#endif
#ifdef MIX54
        CK(cudaFuncSetAttribute(mixed54::pass<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+mixed54::bytes60));
#ifdef NEXT66
        CK(cudaFuncSetAttribute(mixed54::pass<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes+mixed54::bytes60));
#endif
#endif
#ifdef WIDE26
        CK(cudaFuncSetAttribute(qualify26,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
        CK(cudaFuncSetAttribute(chain_forward,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
        CK(cudaFuncSetAttribute(filter_local,cudaFuncAttributeMaxDynamicSharedMemorySize,localBytes));
#endif
#ifdef DELAY42
        CK(cudaMalloc(&sizes,tiled::Saved41<1>::counterWords*4));
#else
        CK(cudaMalloc(&sizes,65536*4));
#endif
#ifdef ROUTE_V1
        CK(cudaMalloc(&counter,(2+buckets)*4));
#else
        CK(cudaMalloc(&counter,4));
#endif
        CK(cudaMalloc(&error,4));
        CK(cudaMalloc(&population,16));
#ifdef USE_CHAIN
        CK(cudaMalloc(&secondSizes,buckets*4));
        CK(cudaMalloc(&chainCounts,chainPlanes*CHAIN_END*4));
#endif
#ifdef PROFILE_TRIM
        for(auto& e:profile)CK(cudaEventCreate(&e));
#endif
        for(auto& e:ev)CK(cudaEventCreate(&e)); for(auto& e:cost114)CK(cudaEventCreate(&e));
#ifdef PROFILE_CHAIN
        for(auto& e:chainTicks)CK(cudaEventCreate(&e));
#endif
        host=(Record*)slots115(); CK(cudaHostRegister(host,3ull<<25,cudaHostRegisterDefault));
    }
    float ms(int i,int j){
        float value; CK(cudaEventElapsedTime(&value,ev[i],ev[j]));return value;
    }
    void solve(Key k,int rounds,U index,const std::string& path){
#ifdef CONST49
        CK(bind49(k));
#endif
#ifdef GROUP43
        U stats43[3]{};
#endif
#ifdef PAIRED
#ifdef AUDIT_MAPS
#ifndef LOCAL_COUNTS
        dump_bitmap(path+".u",u);
#endif
        dump_bitmap(path+".v",v);
#endif
        // The maps for this graph have already been joined and verified.
        CK(cudaEventRecord(ev[6]));
#elif defined(PEER_STAGE)
        CK(cudaEventRecord(ev[0]));
        CK(cudaEventSynchronize(ev[0]));
        pair.trim({k.a,k.b,k.c,k.d});
        CK(cudaEventRecord(ev[6]));
#elif defined(CACHE_STAGE)
        tiled::Key key{k.a,k.b,k.c,k.d};
        CK(cudaEventRecord(ev[0]));
        CK(cudaMemset(error,0,4));
        tiled::process<0>(key,edges,24-tiled::ubits,MAX_CAP,nullptr,packetSizes,packetsBuf,map,u,error,cacheEvents);
        tiled::process<1>(key,edges,24-tiled::vbits,MAX_CAP,u,packetSizes+tiled::cells*U_BANDS,packetsBuf,map,v,error,cacheEvents+3*U_BANDS);
        U failed;
        CK(cudaMemcpy(&failed,error,4,cudaMemcpyDeviceToHost));
        if(failed)throw std::runtime_error("cache stage packet overflow");
        CK(cudaEventRecord(ev[6]));
#elif defined(BAND_STAGE)
        tiled::Key key{k.a,k.b,k.c,k.d};
        constexpr U shift=24-tiled::bandbits;
        CK(cudaEventRecord(ev[0]));
        CK(cudaMemset(error,0,4));
        tiled::process<0>(key,edges,shift,bandCap,nullptr,sizes,reinterpret_cast<uint4*>(a),
                          map,u,error,flags,stages);
#ifdef BAND_DIRECT
        tiled::process<1>(key,edges,shift,vcap,u,sizes,reinterpret_cast<uint4*>(b),
                          map,a,error,flags,stages+4*BANDS,counter,maxActive);
#else
        tiled::process<1>(key,edges,shift,bandCap,u,sizes,reinterpret_cast<uint4*>(a),
                          map,v,error,flags,stages+4*BANDS);
#endif
        U failed;
        CK(cudaMemcpy(&failed,error,4,cudaMemcpyDeviceToHost));
        if(failed)throw std::runtime_error("band capacity exceeded");
        CK(cudaEventRecord(ev[6]));
#else
        auto *data=reinterpret_cast<uint4*>(a);
        tiled::Key key{k.a,k.b,k.c,k.d};
#ifdef SOLO74
        CK(cudaDeviceSynchronize());
        soloMeter.take(0);
#endif
        CK(cudaEventRecord(ev[0]));
        tiled::process<0>(key,edges,24,cap,nullptr,sizes,data,map,u,ev+1);
#ifdef SOLO74
        CK(cudaEventSynchronize(ev[3]));
        soloMeter.take(1);
#endif
#ifdef ROUTE_V1
        if(rounds<CHAIN_END)throw std::runtime_error("insufficient rounds for ROUTE_V1");
        tiled::process<1>(key,edges,24,cap,u,sizes,data,map,b,ev+4,counter,scratch);
#ifdef SOLO74
        CK(cudaEventSynchronize(ev[6]));
        soloMeter.take(2);
#endif
#elif defined(DIRECT_IDS)
        tiled::process<1>(key,edges,24,cap,u,sizes,data,map,a,ev+4,counter,maxActive);
#else
        tiled::process<1>(key,edges,24,cap,u,sizes,data,map,v,ev+4);
#endif
#endif
        CK(cudaMemset(population,0,16));
#ifndef LOCAL_COUNTS
        tiled::pop<<<1024,256>>>(u,words,population);
#endif
#ifdef DIRECT_IDS
        CK(cudaMemcpy(population+1,counter,4,cudaMemcpyDeviceToDevice));
#else
#ifdef SPLIT_SEED
        tiled::pop<<<1024,256>>>(v,boundary,population+1);
        tiled::pop<<<1024,256>>>(secondV,words-boundary,population+1);
#else
        tiled::pop<<<1024,256>>>(v,words,population+1);
#endif
#endif
        L totals[2];
        CK(cudaMemcpy(totals,population,16,cudaMemcpyDeviceToHost));
#ifdef LOCAL_COUNTS
        totals[0]=uTotal;
#endif
        if(totals[1]>maxActive)throw std::runtime_error("V1 capacity");
        U n=totals[1];
#if defined(PAIR_PROBE) || defined(PROBE75)
#ifdef PROBE75
        U overflow75;
        CK(cudaMemcpy(&overflow75,counter+1,sizeof(U),cudaMemcpyDeviceToHost));
        if(overflow75)throw std::runtime_error("routed V overflow");
#endif
        printf(R"({"index":%u,"u_count":%llu,"v_count":%llu,"uv_ms":%.6f})",index,totals[0],totals[1],ms(0,6));
        puts("");fflush(stdout);
        return;
#endif
        std::vector<L> counts={totals[0],n};
#ifdef C32_PREFIX
        auto reportPrefix=[&](){
            std::ostringstream out;
            out<<"{\"index\":"<<index<<",\"cut\":"<<cut21<<",\"counts\":["<<counts[0];
            for(size_t i=1;i<counts.size();i++)out<<','<<counts[i];
            result=out.str()+"]}";
        };
        if(cut21==2){reportPrefix();return;}
#endif
#ifdef FUSED_SEED
        if(rounds<CHAIN_END)throw std::runtime_error("insufficient seed rounds");
#elif !defined(DIRECT_IDS)
        CK(cudaMemset(counter,0,4));
        unpack<<<words/256,256>>>(v,words,a,counter);
        CK(cudaMemcpy(&n,counter,4,cudaMemcpyDeviceToHost));
        if(n!=totals[1])throw std::runtime_error("unpack mismatch");
#endif
        CK(cudaEventRecord(ev[7]));
        double mu=double(n)/buckets;
        U stride=(U(mu+10*std::sqrt(mu)+64)+STRIPE-1)/STRIPE*STRIPE;
        if(L(stride)*buckets>scratch)throw std::runtime_error("stage capacity");
        CK(cudaMemset(error,0,4));
        int first=2;
#ifdef USE_CHAIN
        if(rounds>=CHAIN_END){
            constexpr U aStride=((arenaSplit<maxActive?arenaSplit:maxActive)/buckets/STRIPE)*STRIPE;
            CK(cudaMemset(chainCounts,0,chainPlanes*CHAIN_END*4));
#ifdef ROUTE_V1
            CK(cudaMemcpy(sizes,counter+2,buckets*4,cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(error,counter+1,4,cudaMemcpyDeviceToDevice));
            stride=scratch/buckets/STRIPE*STRIPE;
#ifdef AUDIT42
            dump_bitmap(path+".u",u);
            CK(cudaMemset(map,0,words*4));
            restore_bitmap<<<buckets,256>>>(b,sizes,stride,map);
            CK(cudaGetLastError());
            dump_bitmap(path+".v",map);
#ifdef GROUP43
            CK(cudaMemset(map,0,sizeof(stats43)));
            distribution43<<<buckets,256>>>(k,b,sizes,stride,map);
            CK(cudaGetLastError());
            CK(cudaMemcpy(stats43,map,sizeof(stats43),cudaMemcpyDeviceToHost));
#endif
#endif
#elif defined(DIRECT28)
            direct28::build(k,v,b,counter,error);
#elif defined(FUSED_SEED)
#ifdef SPLIT_SEED
            seed(v,b,sizes,stride,error,k,secondV,boundary);
#else
#ifdef MIX54
            seed(v,a+mixed54::offset,sizes,stride,error,k);
#else
            seed(v,b,sizes,stride,error,k);
#endif
#endif
#else
            CK(cudaMemset(sizes,0,buckets*4));
            for(L j=0;j<n;j+=chunk)
                route<<<(std::min<L>(chunk,n-j)+255)/256,256>>>(k,0,U(j),n,a,b,sizes,stride,error);
            CK(cudaGetLastError());
#endif
            // Start with input in b. Stop after an odd number of actual
            // trim steps, so the compact output of the final step is in a.
            constexpr int stop=CHAIN_END-1;
#ifdef C32_PREFIX
            // Validate seed population even when subsequent trims are omitted.
            if(cut21==3){
                U failed;
                std::vector<U> lengths(buckets);
                CK(cudaMemcpy(lengths.data(),sizes,buckets*4,cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&failed,error,4,cudaMemcpyDeviceToHost));
                L sum=0;
                for(U len:lengths){if(len>stride)failed=1;sum+=len;}
                if(failed || sum!=n)throw std::runtime_error("seed accounting");
                reportPrefix();return;
            }
#endif
#ifdef PROFILE_CHAIN
            CK(cudaEventRecord(chainTicks[0]));
#endif
#ifdef BRIDGE35
            constexpr U width35=BRIDGE35==1?1:2;
            constexpr U limit35=scratch/width35/buckets/STRIPE*STRIPE;
#ifdef EARLY36
            // Seed has consumed the full V bitmap. Reuse its storage on this
            // stream. Mode 3 never reads or writes a global presence plane.
            U *future35=nullptr;
            constexpr U first36=arenaSplit/2/buckets/STRIPE*STRIPE;
#else
            U *future35=b+scratch+L(REPLAY33)*aStride;
#endif
#endif
            for(int r=2;r<stop-1;r++){
                U *outSizes=(r&1)?sizes:secondSizes;
#ifdef WORK48
                // Diagnostic only. Capture the exact input occupancy before
                // the first two sparse passes without modifying routing.
                if(r==2 || r==3){
                    std::vector<U> lengths(buckets);
                    CK(cudaMemcpy(lengths.data(),(r&1)?secondSizes:sizes,buckets*4,cudaMemcpyDeviceToHost));
                    std::ofstream file(path+(r==2?".trim3":".trim4"),std::ios::binary);
                    file.write(reinterpret_cast<const char*>(lengths.data()),buckets*4);
                    file.close();
                    if(!file)throw std::runtime_error("failed occupancy capture");
                }
#endif
                CK(cudaMemset(outSizes,0,buckets*4));
#ifdef DIRECT28
                if(r==2)
                    direct28::pass<true><<<words/direct28::work,direct28::work>>>(k,v,b,a,outSizes,aStride,chainCounts+r,error);
                else
#endif
#ifdef MIX54
                if(r==2)
                    mixed54::pass<0><<<REPLAY33,LOCAL_THREADS,localBytes+mixed54::bytes60>>>(k,a+mixed54::offset,sizes,stride,
                        a,outSizes,chainCounts+r,error,v);
#ifdef NEXT66
                else if(r==3)
                    mixed54::pass<1><<<REPLAY33,LOCAL_THREADS,localBytes+mixed54::bytes60>>>(k,a,secondSizes,mixed54::outStride,
                        b,outSizes,chainCounts+r,error,v);
#endif
                else
#endif
#ifdef WIDE26
                if(r==2)
                    qualify26<<<buckets,SEED26_THREADS,localBytes>>>(k,reinterpret_cast<const uint2*>(b),sizes,stride,
                        a,outSizes,aStride,chainCounts+r,error);
                else
#endif
#ifdef CARRY_END
                if(r>=CARRY_BEGIN && r<=CARRY_END){
#ifdef PACK50
                    constexpr U aw=packedStride(arenaSplit),bw=packedStride(scratch);
#else
                    constexpr U aw=arenaSplit/2/buckets/STRIPE*STRIPE;
                    constexpr U bw=scratch/2/buckets/STRIPE*STRIPE;
#endif
                    auto launch=[&](auto rd,auto wr){
                        constexpr bool R=decltype(rd)::value,W=decltype(wr)::value;
                        U in=R?((r&1)?aw:bw):((r&1)?aStride:stride);
                        U out=W?((r&1)?bw:aw):((r&1)?stride:aStride);
#ifdef PACK50
                        if constexpr(W){
                            L limit=L(out)*buckets;
                            CK(cudaMemset((r&1?b:a)+limit+limit/2,0,limit/4));
                        }
#endif
                        carry_forward<R,W><<<buckets,256>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                            in,(r&1)?b:a,outSizes,out,chainCounts+r,error);
                    };
                    if(r==CARRY_BEGIN)launch(std::false_type{},std::true_type{});
                    else if(r==CARRY_END)launch(std::true_type{},std::false_type{});
                    else launch(std::true_type{},std::true_type{});
                }else
#endif
#ifdef CACHE_FROM
#ifdef CACHE_TAIL
                if(r>=TAIL_FROM)
                    cached_forward<CACHE_TAIL><<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                        (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                else
#endif
#ifdef EXTRA_FROM
#ifdef REPLAY33
#ifdef BRIDGE35
#ifdef EARLY36
                if(r==2){
                    cached_forward<REG33,0,true,3><<<REPLAY33,LOCAL_THREADS,localBytes>>>(
                        k,0,b,sizes,stride,a,secondSizes,first36,chainCounts+r,error,v);
                }else if(r==3){
                    consume35<true><<<buckets,LOCAL_THREADS,localBytes+chfast::fifoBytes53>>>(k,a,secondSizes,first36,
                        b,sizes,limit35,chainCounts+r,error,future35,1);
#else
                if(r==3){
                    if constexpr(BRIDGE35!=3)CK(cudaMemset(future35,0,words*4));
                    cached_forward<REG60,slots60,true,BRIDGE35><<<REPLAY33,LOCAL_THREADS,localBytes+extra60>>>(
                        k,1,a,secondSizes,aStride,b,sizes,limit35,chainCounts+r,error,b+scratch);
#endif
#ifdef THROUGH35
                }else if(r<THROUGH35 && r>=4){
                    constexpr U wideA=arenaSplit/2/buckets/STRIPE*STRIPE;
                    U in=(r&1)?wideA:limit35;
                    U *src35=(r&1)?a:b,*dst35=(r&1)?b:a,*sizes35=(r&1)?secondSizes:sizes;
#ifdef BOTH79
                    if(r>=first79){
                        constexpr U sa=arenaSplit/BOTH79/buckets/STRIPE*STRIPE;
                        constexpr U sb=scratch/BOTH79/buckets/STRIPE*STRIPE;
                        U readStride=(r&1)?sa:sb,writeStride=(r&1)?sb:sa;
                        if(r==first79)
                            both79<true,false><<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,src35,sizes35,in,dst35,outSizes,writeStride,chainCounts+r,error);
                        else if(r+1==THROUGH35)
                            both79<false,true><<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,src35,sizes35,readStride,dst35,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                        else
                            both79<false,false><<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,src35,sizes35,readStride,dst35,outSizes,writeStride,chainCounts+r,error);
                    }else
#endif
                    if(r+1<THROUGH35)
                        consume35<true><<<buckets,LOCAL_THREADS,localBytes+chfast::fifoBytes53>>>(k,src35,sizes35,in,dst35,outSizes,
                            (r&1)?limit35:wideA,chainCounts+r,error,future35,r&1);
                    else
                        consume35<false><<<buckets,LOCAL_THREADS,localBytes+chfast::fifoBytes53>>>(k,src35,sizes35,in,dst35,outSizes,
                            (r&1)?stride:aStride,chainCounts+r,error,future35,r&1);
#else
                }else if(r==4){
                    consume35<<<buckets,LOCAL_THREADS,localBytes+chfast::fifoBytes53>>>(k,b,sizes,limit35,a,secondSizes,
                        aStride,chainCounts+r,error,future35);
#endif
                }else
#endif
                if(r<END33)
                    cached_forward<REG33,0,true><<<REPLAY33,LOCAL_THREADS,localBytes>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                        (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error,
#ifdef EARLY36
                        v);
#else
                        b+scratch);
#endif
                else
#endif
#ifdef EARLY48
                if(r==2 || r==3)
                    cached_forward<CHAIN_CACHE,EARLY48><<<buckets,LOCAL_THREADS,localBytes+EARLY48/3*2*LOCAL_THREADS*4>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                        (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                else
#endif
                if(r>=CACHE_FROM && (r<EXTRA_FROM || r>=EXTRA_UNTIL))
                    cached_forward<CHAIN_CACHE,0><<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                        (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                else
#endif
                if(r>=CACHE_FROM)
                    cached_forward<CHAIN_CACHE><<<buckets,LOCAL_THREADS,localBytes+extraBytes>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                        (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                else
#endif
                chain_forward<<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,(r&1)?a:b,(r&1)?secondSizes:sizes,
                    (r&1)?aStride:stride,(r&1)?b:a,outSizes,(r&1)?stride:aStride,chainCounts+r,error);
                CK(cudaGetLastError());
#ifdef COUNT53
                chfast::sum53<<<(buckets+255)/256,256>>>(outSizes,chainCounts+r);
                CK(cudaGetLastError());
#endif
#ifdef C32_PREFIX
                if(cut21==r+1){
                    U failed, seq[CHAIN_END];
                    CK(cudaMemcpy(seq,chainCounts,CHAIN_END*4,cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&failed,error,4,cudaMemcpyDeviceToHost));
                    if(failed)throw std::runtime_error("prefix overflow");
                    for(int i=2;i<=r;i++)counts.push_back(seq[i]);
                    reportPrefix();return;
                }
#endif
#ifdef PROFILE_CHAIN
                if(r==2 || r==3 || r==7 || r==15 || r==31 || r==63)
                    CK(cudaEventRecord(chainTicks[r==2?1:r==3?2:r==7?3:r==15?4:r==31?5:6]));
#endif
#ifdef AUDIT42
                if(r==2 || r==3){
                    CK(cudaMemset(map,0,words*4));
                    restore_bitmap<<<buckets,256>>>(r==2?a:b,outSizes,r==2?aStride:stride,map);
                    CK(cudaGetLastError());
                    dump_bitmap(path+(r==2?".u2":".v2"),map);
                }
#endif
#ifdef AUDIT_MAPS
                if(r==2 || r==3){
                    CK(cudaMemset(v,0,words*4));
#ifdef BRIDGE35
#ifdef EARLY36
                    if(r==2)restore_bitmap<<<buckets,256>>>(a,outSizes,first36,v,2);
                    else
#endif
#ifdef NEXT66
                    if(r==2)restore_bitmap<<<buckets,256>>>(a,outSizes,mixed54::outStride,v,1,mixed54::second);
                    else
#endif
                    if(r==3)restore_bitmap<<<buckets,256>>>(b,outSizes,limit35,v,width35);
                    else
#endif
                    restore_bitmap<<<buckets,256>>>((r&1)?b:a,outSizes,(r&1)?stride:aStride,v);
                    CK(cudaGetLastError());
                    dump_bitmap(path+(r==2?".u2":".v2"),v);
                }
#endif
            }
            filter_local<<<buckets,LOCAL_THREADS,localBytes>>>(k,0,b,sizes,stride,a,chainCounts+stop-1);
            CK(cudaGetLastError());
            U seq[CHAIN_END];
            CK(cudaMemcpy(seq,chainCounts,CHAIN_END*4,cudaMemcpyDeviceToHost));
            for(int r=2;r<stop;r++){
                if(seq[r]>n)throw std::runtime_error("chained count mismatch at trim "+std::to_string(r+1)+" from "+std::to_string(n)+" to "+std::to_string(seq[r]));
                n=seq[r]; counts.push_back(n);
            }
            first=stop;
        }
#endif
        for(int r=first;r<rounds && n;r++){
            CK(cudaMemset(counter,0,4));
#ifdef USE_LATE
#ifdef DIRECT24
            if(n<=LATE_LIMIT)direct24::run(k,r&1,n,a,b,counter);
#else
            if(n<=LATE_LIMIT)late(k,r&1,n,a,b,counter,error,sizes);
#endif
            else
#endif
#ifdef EARLY_WIDE
#ifndef WIDE_MIN
#define WIDE_MIN 20000000u
#endif
            if(n>=WIDE_MIN && 2ull*sp2::stride_for<14>(n)*16384<=sp2::scratch_words)
                sp2::run<sp2::WIDE,14,0>(k,r&1,n,a,b,counter,error,sizes);
            else
#endif
#ifdef SPARSE_V2
            alternate(k,r&1,n,a,b,counter,error,sizes);
#else
#ifdef USE_ALTERNATE
            if(n>20000000) alternate(k,r&1,n,a,b,counter,error,sizes);
            else
#endif
            {
                CK(cudaMemset(sizes,0,4*buckets));
                for(L j=0;j<n;j+=chunk)
                    route<<<(std::min<L>(chunk,n-j)+255)/256,256>>>(k,r&1,U(j),n,a,b,sizes,stride,error);
                filter_local<<<buckets,LOCAL_THREADS,localBytes>>>(k,r&1,b,sizes,stride,a,counter);
            }
#endif
            CK(cudaGetLastError());
            CK(cudaMemcpy(&n,counter,4,cudaMemcpyDeviceToHost));
            if(n>counts.back())throw std::runtime_error("invalid trim count");
            counts.push_back(n);
#ifdef PROFILE_TRIM
            if(r==2 || r==3 || r==7 || r==15 || r==31 || r==63)
                CK(cudaEventRecord(profile[r==2?0:r==3?1:r==7?2:r==15?3:r==31?4:5]));
#endif
        }
        U over;
        CK(cudaMemcpy(&over,error,4,cudaMemcpyDeviceToHost));
        if(over)throw std::runtime_error("routed bucket overflow");
#ifdef C32_PREFIX
        reportPrefix();return;
#endif
        CK(cudaEventRecord(ev[8]));
        if(12ull*n+64>(1ull<<25))throw std::runtime_error("slot capacity");
        auto* slot=(unsigned char*)host+((index%3ull)<<25);
        Record* dst=reinterpret_cast<Record*>(b);
        double material=0,transfer=0,writes=0; for(U j=0;j<n;j+=blockRecords){ CK(cudaEventRecord(cost114[0]));
            U m=std::min(blockRecords,n-j);
            materialize<<<(m+255)/256,256>>>(k,~0u,m,a+j,dst);
            CK(cudaGetLastError());
            CK(cudaEventRecord(cost114[1]));
            CK(cudaMemcpyAsync(slot+64+12ull*j,dst,12ull*m,cudaMemcpyDeviceToHost,0));
            CK(cudaEventRecord(cost114[2]));
            CK(cudaEventSynchronize(cost114[2]));
            float ma,cp;
            CK(cudaEventElapsedTime(&ma,cost114[0],cost114[1]));
            CK(cudaEventElapsedTime(&cp,cost114[1],cost114[2]));
            material+=ma; transfer+=cp;
            auto startWrite=std::chrono::steady_clock::now();

            writes+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-startWrite).count();
        }
        ((U*)slot)[0]=index; ((U*)slot)[1]=n; ((U*)slot)[2]=0xc32115;
        CK(cudaEventRecord(ev[9]));CK(cudaEventSynchronize(ev[9]));
#ifdef SOLO74
        soloMeter.take(3);
#endif
#ifdef PAIRED
        std::ostringstream line;
        line.precision(12);
        line<<"{\"index\":"<<index<<",\"uv_ms\":"<<pairTime
            <<",\"gpu_ms\":"<<pairTime+ms(6,9)<<",\"unpack_ms\":"<<ms(6,7)
            <<",\"sparse_ms\":"<<ms(7,8)<<",\"counts\":["<<counts[0];
        for(size_t i=1;i<counts.size();i++)line<<','<<counts[i];
#ifdef PROFILE_CHAIN
        line<<"],\"chain_ms\":[";
        for(int j=0;j<8;j++){
            float dt;
            CK(cudaEventElapsedTime(&dt,j?chainTicks[j-1]:ev[7],j==7?ev[8]:chainTicks[j]));
            if(j)line<<',';
            line<<dt;
        }
#endif
#if defined(CACHE_FROM) && (defined(AUDIT_MAPS) || defined(COUNT25))
        U hits[CHAIN_END];
        CK(cudaMemcpy(hits,chainCounts+CHAIN_END,sizeof(hits),cudaMemcpyDeviceToHost));
        line<<"],\"cache_hits\":["<<hits[0];
        for(int j=1;j<CHAIN_END;j++)line<<','<<hits[j];
#ifdef WORDCOUNT34
        U tapeWords[CHAIN_END];
        CK(cudaMemcpy(tapeWords,chainCounts+2*CHAIN_END,sizeof(tapeWords),cudaMemcpyDeviceToHost));
        line<<"],\"tape_words\":["<<tapeWords[0];
        for(int j=1;j<CHAIN_END;j++)line<<','<<tapeWords[j];
#endif
#endif
        result=line.str()+"]}";
#else
        printf(R"({"index":%u,"uv_ms":%.6f,"gpu_ms":%.6f,"unpack_ms":%.6f,"sparse_ms":%.6f,"material_ms":%.6f,"d2h_ms":%.6f,"write_ms":%.6f,"counts":[%llu)",index,ms(0,6),ms(0,9),ms(6,7),ms(7,8),material,transfer,writes,counts[0]);
        for(size_t i=1;i<counts.size();i++)printf(",%llu",counts[i]);
#ifdef GROUP43
        printf("],\"distribution43\":[%u,%u,%u",stats43[0],stats43[1],stats43[2]);
#endif
#ifdef PROFILE_CHAIN
        printf("],\"chain_ms\":[");
        for(int j=0;j<8;j++){
            float dt;
            CK(cudaEventElapsedTime(&dt,j?chainTicks[j-1]:ev[7],j==7?ev[8]:chainTicks[j]));
            printf("%s%.6f",j?",":"",dt);
        }
#endif
#ifdef PROFILE_TRIM
        if(counts.size()>=64){
            printf("],\"trim_ms\":[");
            for(int i=0;i<6;i++){
                float dt;
                CK(cudaEventElapsedTime(&dt,i?profile[i-1]:ev[7],profile[i]));
                printf("%s%.5f",i?",":"",dt);
            }
        }
#endif
#ifdef PROFILE_UV
        printf("],\"stage_ms\":[%.6f,%.6f,%.6f,%.6f",ms(0,2),ms(2,3),ms(3,5),ms(5,6));
#endif
#ifdef SOLO74
        soloMeter.printSolo();
#endif
#ifdef TIME77
        printf("],\"prefix77\":[%.6f,%.6f,%.6f",tiled::prefix77[0],tiled::prefix77[1],tiled::prefix77[2]);
#endif
#ifdef REPLAY78
        printf("],\"replay78\":[%u,%llu",tiled::window78++&7,tiled::hits78);
        for(auto& group:tiled::times78)for(float t:group)printf(",%.6f",t);
#endif
        puts("]}");fflush(stdout);
#endif
    }
};
#ifndef PAIRED
int main(int argc,char** argv)try{
    if(argc!=3)throw std::runtime_error("persistent ROUNDS OUT_DIR");
    int rounds=parse(argv[1],10,2,10000);
#ifdef PROBE75
    if(rounds!=128 || std::string(argv[2])!="-")throw std::runtime_error("probe75 expects 128 -");
#endif
#ifdef PAIR_PROBE
    if(rounds!=2 || std::string(argv[2])!="-")throw std::runtime_error("pair probe expects 2 -");
#endif
#ifdef SINGLE_BLOCK84
    CK(cudaInitDevice(0,cudaDeviceScheduleBlockingSync,cudaInitDeviceFlagsAreValid));
    unsigned flags84=0;
    CK(cudaGetDeviceFlags(&flags84));
    if((flags84&cudaDeviceScheduleMask)!=cudaDeviceScheduleBlockingSync)
        throw std::runtime_error("blocking waits unavailable");
#endif
    Engine engine;
#ifdef SINGLE_BLOCK84
    CK(cudaEventDestroy(engine.ev[9]));
    CK(cudaEventCreateWithFlags(&engine.ev[9],cudaEventBlockingSync));
#endif
    std::string line;
    U index=0;
    while(std::getline(std::cin,line)){
        std::istringstream in(line);
        std::string a,b,c,d,extra;
        if(!(in>>a>>b>>c>>d) || in>>extra)throw std::runtime_error("expected four key words");
        Key k{parse(a,16,0,~0ull),parse(b,16,0,~0ull),parse(c,16,0,~0ull),parse(d,16,0,~0ull)};
        engine.solve(k,rounds,index,std::string(argv[2])+"/"+std::to_string(index)+".bin");
        ++index;
    }
    if(!std::cin.eof())throw std::runtime_error("input failed"); CK(cudaHostUnregister(engine.host));
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}

#endif
