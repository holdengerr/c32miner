// Process two U/V pairs in sequence, then both sparse tails concurrently.
// uv_ms includes reassembly. gpu_ms excludes waiting for the other graph.
// The external meter includes waiting and the full CPU search.
#ifdef SPLIT_SEED
#define FUSED_SEED
#define LOCAL_COUNTS
#endif
#define PAIRED
#define USE_CHAIN
#define CHAIN_END 80
#define USE_LATE
#define LATE_LOG 10
#ifdef C32_PREFIX
// Benchmark-only. A prefix emits populations, never a solve or a proof.
#if !defined(FUSED_SEED) || !defined(LOCAL_COUNTS) || defined(SPLIT_SEED) || defined(AUDIT_MAPS)
#error "prefix mode requires the ordinary fused pair and local U counts"
#endif
static int cut21;
#endif
#include "persistent.cu"
#include <future>
#include <memory>
#undef BURST
#ifdef PEER_BURST
#define BURST PEER_BURST
#endif
#ifdef COOP58
#include <cooperative_groups.h>
#endif
#define PEER_LIBRARY
namespace halves {
#include "../packed/peer_cache.cu"
}

#ifdef ORDER69
#include "order69.cuh"
#endif
#ifdef TRACE69
#include "locality69.cuh"
#endif
#ifdef TRACE52
#if !defined(TIMES37) || !defined(CODE52) || !defined(COUNT37)
#error "TRACE52 needs a counted coded build"
#endif
// Diagnostic only, after emit has consumed flags. Each warp counts the
// occupied, exceptional, reloaded and exceptionally reloaded records.
__global__ void scan52(halves::Buffers b,const U* sizes,U* hist){
    U j=blockIdx.x*blockDim.x+threadIdx.x;
    U stat[4]={};
    const U *tags=reinterpret_cast<const U*>(b.ids)+2*halves::code52::N;
    for(;j<halves::code52::N;j+=gridDim.x*blockDim.x){
        if(j%MAX_CAP>=sizes[j/MAX_CAP])continue;
        bool escape=(tags[j]>>24)==255;
        bool reload=b.flags[j]!=0;
        ++stat[0];
        stat[1]+=escape;stat[2]+=reload;stat[3]+=(escape&&reload);
    }
    for(int j=0;j<4;j++){
        for(U delta=16;delta;delta>>=1)stat[j]+=__shfl_down_sync(0xffffffffu,stat[j],delta);
        if(!(threadIdx.x&31))atomicAdd(hist+j,stat[j]);
    }
}
#endif
#ifdef PHASE29
#include "meter29.cuh"
#endif
bool read_key(Key& k){
    std::string line;
    if(!std::getline(std::cin,line)){
        if(std::cin.eof())return false;
        throw std::runtime_error("stdin failure");
    }
    std::istringstream in(line);
    std::string a,b,c,d,extra;
    if(!(in>>a>>b>>c>>d)||(in>>extra))throw std::runtime_error("expected four key words");
    k={parse(a,16,0,~0ull),parse(b,16,0,~0ull),parse(c,16,0,~0ull),parse(d,16,0,~0ull)};
    return true;
}
#ifdef PROBE59
#define main paired_main
#endif
int main(int argc,char** argv)try{
    if(argc!=3)throw std::runtime_error("paired ROUNDS OUT_DIR");
    int rounds=parse(argv[1],10,2,10000);
#ifdef BLOCK84
    // Initialize both primary contexts before init_pair selects a device.
    // The third argument tells CUDA to apply the requested device flags.
    for(int d=0;d<2;d++)
        CK(cudaInitDevice(d,cudaDeviceScheduleBlockingSync,cudaInitDeviceFlagsAreValid));
#endif
#ifdef C32_PREFIX
    if(rounds!=128)throw std::runtime_error("prefix mode expects 128 and a cut");
    cut21=parse(argv[2],10,1,128);
    if(cut21!=1 && cut21!=2 && cut21!=3 && cut21!=8 && cut21!=28 && cut21!=128)
        throw std::runtime_error("unknown cut: 1=U 2=UV 3=seed 8/28/128=after trim");
#endif
#ifdef REPEAT55
    const char *probe=getenv("C32_PROBE55");
    if(!probe || !probe[0] || !probe[1] || probe[2] || probe[0]<'0' || probe[0]>'5' ||
       (probe[1]!='0' && probe[1]!='2' && probe[1]!='4') || ((probe[0]=='0')!=(probe[1]=='0')))
        throw std::runtime_error("expected C32_PROBE55 stage and extra count");
    halves::stage55=probe[0]-'0';halves::extra55=probe[1]-'0';
#endif
    halves::Local g[2]{};
    constexpr L packets=L(halves::cells)*MAX_CAP;
    static_assert(halves::packetBytes*packets>=4ull*(arenaSplit+scratch));
#ifdef MIX54
    static_assert(mixed54::offset<=arenaSplit);
    static_assert(halves::packetBytes*packets>=4ull*(L(mixed54::offset)+scratch+L(mixed54::wide)*buckets));
#endif
#ifdef EARLY36
    static_assert(L(REPLAY33)*(std::max(arenaSplit,scratch)/buckets)<=words);
#else
#ifdef BRIDGE35
    static_assert(halves::packetBytes*packets>=4ull*(L(arenaSplit)+scratch+
                  L(REPLAY33)*(arenaSplit/buckets)+words));
#endif
#ifdef REPLAY33
    static_assert(halves::packetBytes*packets>=4ull*(L(arenaSplit)+scratch+
                  L(REPLAY33)*(std::max(arenaSplit,scratch)/buckets)));
#endif
#endif
#if defined(DIRECT28) && defined(TAPE28)
    static_assert(halves::packetBytes*packets >= 4ull*(L(arenaSplit)+words+direct28::warpCount+maxActive));
#endif
#ifdef PACK27
    static_assert(4ull*arenaSplit+6ull*scratch<=halves::packetBytes*packets);
    if(halves::init_pair(g,edges,32,MAX_CAP,packets))return 6;
#elif defined(WIDE26)
    // Byte capacity for a 32-bit U2 destination plus the wide seed source.
    constexpr L reserve26=2*((4ull*arenaSplit+8ull*scratch+2*halves::packetBytes-1)/(2*halves::packetBytes));
    static_assert(halves::packetBytes==40 && reserve26%2==0);
#ifdef REUSE26
    // Each local live plane covers half of C32. The two maps are full size.
    static_assert(halves::packetBytes*reserve26 >= halves::packetBytes*packets+3ull*(edges/8));
#endif
    if(halves::init_pair(g,edges,32,MAX_CAP,std::max(packets,reserve26)))return 6;
#else
    if(halves::init_pair(g,edges,32,MAX_CAP,packets))return 6;
#endif
    std::unique_ptr<Engine> worker[2];
    for(int d=0;d<2;d++){
        CK(cudaSetDevice(d));
#ifdef BLOCK84
        unsigned flags84=0;
        CK(cudaGetDeviceFlags(&flags84));
        if((flags84&cudaDeviceScheduleMask)!=cudaDeviceScheduleBlockingSync)
            throw std::runtime_error("blocking CUDA host waits unavailable on device "+std::to_string(d));
#endif
        worker[d]=std::make_unique<Engine>(reinterpret_cast<U*>(g[d].data));
#ifdef BLOCK84
        // Host event waits have their own policy. Only ev[9] is synchronized
        // on the paired path. Retain timing and leave GPU-only events alone.
        auto& done84=worker[d]->ev[9];
        CK(cudaEventDestroy(done84));
        CK(cudaEventCreateWithFlags(&done84,cudaEventBlockingSync));
#endif
    }
#ifdef SPLIT_SEED
    // Keep both graphs' V halves live until both sparse searches finish.
    U* halvesV[2][2];
    for(int d=0;d<2;d++){
        CK(cudaSetDevice(d));
        halvesV[0][d]=g[d].live[1];
        CK(cudaMalloc(&halvesV[1][d],halves::word_count(d,edges)*sizeof(U)));
    }
#endif
#ifdef PHASE29
    phase29::Meter meter;
#endif
    Key keys[2];
    using Clock=std::chrono::steady_clock;
    for(U base=0;read_key(keys[0]);base+=2){
        int jobs=read_key(keys[1])?2:1;
#ifdef PHASE29
        if(jobs!=2)throw std::runtime_error("phase run needs paired headers");
        meter.take(0);
#endif
#ifdef TIMES37
#ifdef CHECK70
        L stats70[2][2][2][3]{};
        auto count70=[&](int dest,int side,U ways){
            for(int d=0;d<2;d++){
                CK(cudaSetDevice(d));
                std::vector<U> lens(halves::cells*ways);
                CK(cudaMemcpy(lens.data(),g[d].counts,lens.size()*4,cudaMemcpyDeviceToHost));
                for(U i=0;i<lens.size();i++){
                    auto &z=stats70[dest][side][i%ways];
                    z[0]+=lens[i];z[1]=std::max(z[1],L(lens[i]));
                    z[2]+=lens[i]==0;
                    if(lens[i]>MAX_CAP/ways)throw std::runtime_error("queue overflow");
                }
            }
        };
#endif
        float stage37[2][10]{};
#ifdef TRACE56
#if !defined(OWN56) || defined(GLOBAL56) || defined(POP30)
#error "TRACE56 needs shared primary output and free total counters"
#endif
        L trace56[2][2][4]{};
        auto inspect56=[&](int dest,int side){
            auto h=trace56[dest][side];
            for(int d=0;d<2;d++){
                CK(cudaSetDevice(d));
                L primary;
                CK(cudaMemcpy(&primary,g[d].total,8,cudaMemcpyDeviceToHost));
                h[0]+=primary;
                std::vector<U> bins(halves::cell_count(d));
                CK(cudaMemcpy(bins.data(),g[d].counts,bins.size()*4,cudaMemcpyDeviceToHost));
#ifdef RANGE58
                std::vector<U> ranges(32*halves::cells);
                CK(cudaMemcpy(ranges.data(),g[d].buf.owner,ranges.size()*sizeof(U),cudaMemcpyDeviceToHost));
                for(U j=0;j<16*halves::cells;j++){
                    U lo=MAX_CAP-ranges[j],hi=ranges[j+16*halves::cells];
                    if(!hi)continue;
                    if(lo>=hi || hi>bins[j%halves::cells])throw std::runtime_error("bad range");
                    scans58[dest][side]+=hi-lo;
                }
#endif
                for(U n:bins){
                    h[1]+=n;
                    h[2]=std::max(h[2],L(n+halves::first56));
                }
                std::vector<unsigned char> lengths(bins.size()*256);
                CK(cudaMemcpy(lengths.data(),g[d].buf.owner,lengths.size(),cudaMemcpyDeviceToHost));
                for(U n:lengths){
                    if(n>OWN56)throw std::runtime_error("bad private count");
                    h[3]+=n;
                }
            }
        };
#endif
#ifdef COUNT37
        L packets37[2][2]{};
#ifdef RANGE58
        L scans58[2][2]{};
#endif
#ifdef TRACE52
        L counts52[2][2][4]{};
#endif
        auto count37=[&](int dest,int side){
            for(int d=0;d<2;d++){
                CK(cudaSetDevice(d));
#ifdef TRACE52
                U *tmp=g[d].incoming;
                CK(cudaMemset(tmp,0,16));
                scan52<<<4096,256>>>(g[d].buf,g[d].counts,tmp);
                U hist[4];
                CK(cudaMemcpy(hist,tmp,16,cudaMemcpyDeviceToHost));
                for(int j=0;j<4;j++)counts52[dest][side][j]+=hist[j];
#endif
                std::vector<U> bins(halves::cell_count(d));
                CK(cudaMemcpy(bins.data(),g[d].counts,bins.size()*sizeof(U),cudaMemcpyDeviceToHost));
#ifdef RANGE58
                std::vector<U> ranges(32*halves::cells);
                CK(cudaMemcpy(ranges.data(),g[d].buf.owner,ranges.size()*sizeof(U),cudaMemcpyDeviceToHost));
                for(U j=0;j<16*halves::cells;j++){
                    U lo=MAX_CAP-ranges[j],hi=ranges[j+16*halves::cells];
                    if(!hi)continue;
                    if(lo>=hi || hi>bins[j%halves::cells])throw std::runtime_error("bad range");
                    scans58[dest][side]+=hi-lo;
                }
#endif
                for(U n:bins){
                    n+=halves::reserved38;
                    if(n>MAX_CAP)throw std::runtime_error("invalid packet count");
                    packets37[dest][side]+=n;
                }
            }
        };
#endif
#endif
        for(int dest=0;dest<jobs;dest++){
            auto begin=Clock::now();
            for(int i=0;i<2;i++){
                CK(cudaSetDevice(i));CK(cudaMemsetAsync(g[i].fail,0,4,g[i].stream));
            }
#ifdef SPLIT_SEED
            for(int i=0;i<2;i++)g[i].live[1]=halvesV[dest][i];
#endif
            auto k=keys[dest];
#ifdef CONST49
            for(int i=0;i<2;i++){
                CK(cudaSetDevice(i));
                CK(bind49(k));
            }
#endif
#ifdef TIMES37
            float* ms=stage37[dest];
#else
            float ms[10];
#endif
            halves::run<0>(g,{k.a,k.b,k.c,k.d},edges,32-halves::routeBits,MAX_CAP,ms);
#ifdef CHECK70
            count70(dest,0,halves::ways70<0>);
#endif
#ifdef ORDER69
            order69::run(g[0],0,dest?173:53,std::string(argv[2])+"/"+std::to_string(base+dest)+".bin");
#endif
#ifdef TRACE69
            locality69::trace(g,0,std::string(argv[2])+"/"+std::to_string(base+dest)+".bin");
#endif
#ifdef TRACE56
            inspect56(dest,0);
#endif
#ifdef COUNT37
            count37(dest,0);
#endif
#ifdef C32_PREFIX
            if(cut21!=1)
#endif
#ifdef GATHER67
            // Audit U before assigning the same storage to V.
            U* assembled=worker[dest]->v;
#ifdef AUDIT_MAPS
            CK(cudaSetDevice(dest));
            for(int i=0;i<2;i++){
                U* dst=assembled+halves::word_offset(i,edges);
                L bytes=halves::word_count(i,edges)*sizeof(U);
                if(i==dest)CK(cudaMemcpy(dst,g[i].live[0],bytes,cudaMemcpyDeviceToDevice));
                else CK(cudaMemcpyPeer(dst,dest,g[i].live[0],i,bytes));
            }
            dump_bitmap(std::string(argv[2])+"/"+std::to_string(base+dest)+".bin.u",assembled);
#endif
            U* savedV=g[dest].live[1];
            g[dest].live[1]=assembled+halves::word_offset(dest,edges);
            halves::run<1>(g,{k.a,k.b,k.c,k.d},edges,32-halves::routeBits,MAX_CAP,ms+5,assembled,dest);
            g[dest].live[1]=savedV;
#else
            halves::run<1>(g,{k.a,k.b,k.c,k.d},edges,32-halves::routeBits,MAX_CAP,ms+5);
#endif
#ifdef CHECK70
            count70(dest,1,halves::ways70<1>);
#endif
#ifdef ORDER69
            order69::run(g[0],1,dest?173:53,std::string(argv[2])+"/"+std::to_string(base+dest)+".bin");
#endif
#ifdef TRACE69
            locality69::trace(g,1,std::string(argv[2])+"/"+std::to_string(base+dest)+".bin");
#endif
#ifdef TRACE56
            inspect56(dest,1);
#endif
#ifdef COUNT37
            count37(dest,1);
#endif
#ifdef LOCAL_COUNTS
            worker[dest]->uTotal=0;
#if !defined(POP30) && !defined(POP67)
            for(int i=0;i<2;i++){
                CK(cudaSetDevice(i));
                CK(cudaMemsetAsync(g[i].total,0,8,g[i].stream));
                halves::pop<<<1024,256,0,g[i].stream>>>(g[i].live[0],halves::word_count(i,edges),g[i].total);
                CK(cudaGetLastError());
            }
#endif
#endif
            for(int i=0;i<2;i++){
                CK(cudaSetDevice(i));U fail;
#ifdef LOCAL_COUNTS
                L count;
                CK(cudaStreamSynchronize(g[i].stream));
                CK(cudaMemcpy(&count,g[i].total,8,cudaMemcpyDeviceToHost));
                worker[dest]->uTotal+=count;
#endif
                CK(cudaMemcpy(&fail,g[i].fail,4,cudaMemcpyDeviceToHost));
                if(fail)throw std::runtime_error("peer packet overflow");
            }
            CK(cudaSetDevice(dest));
            Engine& w=*worker[dest];
#ifdef C32_PREFIX
            if(cut21==1){
                w.result="{\"index\":"+std::to_string(base+dest)+",\"cut\":1,\"counts\":["+std::to_string(w.uTotal)+"]}";
                continue;
            }
#endif
#ifdef GATHER67
            int src=1-dest;
#if GATHER67 > 0
            CK(cudaSetDevice(src));
            CK(cudaStreamSynchronize(g[src].transfer));
            CK(cudaSetDevice(dest));
#else
            CK(cudaMemcpyPeerAsync(assembled+halves::word_offset(src,edges),dest,
                g[src].live[1],src,halves::word_count(src,edges)*sizeof(U),g[dest].stream));
            CK(cudaStreamSynchronize(g[dest].stream));
#endif
#elif defined(SPLIT_SEED)
            w.v=g[0].live[1];w.secondV=g[1].live[1];
            w.boundary=halves::word_count(0,edges);
#else
            for(int side=0;side<2;side++){
#ifdef LOCAL_COUNTS
#ifndef AUDIT_MAPS
                if(!side)continue;
#endif
                U* out=w.v;
#else
                U* out=side?w.v:w.u;
#endif
                for(int i=0;i<2;i++){
                    U *dst=out+halves::word_offset(i,edges);
                    L bytes=halves::word_count(i,edges)*sizeof(U);
                    if(i==dest)CK(cudaMemcpyAsync(dst,g[i].live[side],bytes,cudaMemcpyDeviceToDevice,g[dest].stream));
                    else CK(cudaMemcpyPeerAsync(dst,dest,g[i].live[side],i,bytes,g[dest].stream));
                }
#if defined(AUDIT_MAPS) && defined(LOCAL_COUNTS)
                // Stage the U bitmap in V storage before assembling V1.
                if(!side){
                    CK(cudaStreamSynchronize(g[dest].stream));
                    dump_bitmap(std::string(argv[2])+"/"+std::to_string(base+dest)+".bin.u",w.v);
                }
#endif
            }
            CK(cudaStreamSynchronize(g[dest].stream));
#endif
#ifdef PHASE29
            meter.take(dest+1);
#endif
            w.pairTime=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        }
        auto finish=[&](int d){
#ifdef C32_PREFIX
            if(cut21==1)return;
#endif
            CK(cudaSetDevice(d));
            worker[d]->solve(keys[d],rounds,base+d,std::string(argv[2])+"/"+std::to_string(base+d)+".bin");
        };
        std::future<void> other;
        if(jobs==2)other=std::async(std::launch::async,finish,1);
        finish(0);
        if(jobs==2)other.get();
#ifdef PHASE29
        meter.take(3);
        meter.append(worker[0]->result);
#endif
#ifdef TIMES37
        for(int i=0;i<jobs;i++){
            auto &row=worker[i]->result;
            row.pop_back();
#ifdef CHECK70
            row+=",\"queues70\":[";
            for(int j=0;j<12;j++)row+=(j?",":"")+std::to_string(stats70[i][j/6][j/3%2][j%3]);
            row+="]";
#endif
#ifdef TRACE56
            row+=",\"trace56\":[";
            for(int j=0;j<8;j++)row+=(j?",":"")+std::to_string(trace56[i][j/4][j%4]);
            row+="]";
#endif
#ifdef REPEAT55
            row+=",\"probe55\":\""+std::string(probe)+"\"";
#endif
#ifdef COUNT37
#ifdef TRACE52
            row+=",\"counts52\":[";
            for(int j=0;j<8;j++)row+=(j?",":"")+std::to_string(counts52[i][j/4][j%4]);
            row+="]";
#endif
#ifdef RANGE58
            row+=",\"scans58\":["+std::to_string(scans58[i][0])+","+std::to_string(scans58[i][1])+"]";
#endif
            row+=",\"packets37\":["+std::to_string(packets37[i][0])+","+std::to_string(packets37[i][1])+"]";
#endif
            row+=",\"uv_stages\":[";
            for(int j=0;j<10;j++)row+=(j?",":"")+std::to_string(stage37[i][j]);
            row+="]}";
        }
#endif
        for(int i=0;i<jobs;i++)std::cout<<worker[i]->result<<std::endl;
    }
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
