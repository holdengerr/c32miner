#undef CTAS
#define PEER_LIBRARY
#define SPLIT 1
namespace peer {
#include "../packed/peer.cu"
struct Pair {
    Local g[2]{};
    static constexpr L n=1ull<<32,b=32;
    static constexpr U cap=8192+8192/20+48;
    void init(){
    int devices=0;
    CU(cudaGetDeviceCount(&devices));
    if(devices<2){fprintf(stderr,"two visible GPUs required\n");throw std::runtime_error("P2P required");}
    for(int d=0;d<2;d++){
        int allowed=0;
        CU(cudaDeviceCanAccessPeer(&allowed,d,1-d));
        if(!allowed){fprintf(stderr,"peer access unsupported %d->%d\n",d,1-d);throw std::runtime_error("P2P required");}
    }
    for(int d=0;d<2;d++){
        CU(cudaSetDevice(d));
        auto rc=cudaDeviceEnablePeerAccess(1-d,0);
        if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CU(rc);
        char pci[64]{};
        CU(cudaDeviceGetPCIBusId(pci,sizeof(pci),d));
        fprintf(stderr,"peer device=%d pci=%s bits=%llu cap=%u allocation_bytes=%llu\n",d,pci,b,cap,48ull*32768*cap+2*n/8+std::max(n/8,32768ull*cap)+32768*4+12);
        auto &a=g[d];
        CU(cudaStreamCreateWithFlags(&a.stream,cudaStreamNonBlocking));
        for(auto &e:a.tick) CU(cudaEventCreate(&e));
        a.counts=allocate<U>(32768);
        a.map=allocate<U>(n/32);a.incoming=allocate<U>(std::max(n/32,8192ull*cap));
        a.live[0]=allocate<U>(n/64);a.live[1]=allocate<U>(n/64);
        a.fail=allocate<U>(1);a.total=allocate<L>(1);
        a.data=allocate<uint4>(3ull*32768*cap);
    }

    CU(cudaSetDevice(0));
    }
    void trim(Key k){
        float ms[8];
        for(int i=0;i<2;i++){
            CU(cudaSetDevice(i));
            CU(cudaMemsetAsync(g[i].fail,0,4,g[i].stream));
        }
        run<0>(g,k,n,24,cap,ms);
        run<1>(g,k,n,24,cap,ms+4);
        for(int i=0;i<2;i++){
            CU(cudaSetDevice(i));
            U bad;
            CU(cudaMemcpy(&bad,g[i].fail,4,cudaMemcpyDeviceToHost));
            if(bad)throw std::runtime_error("peer capacity");
        }
        CU(cudaSetDevice(0));
        for(int side=0;side<2;side++){
            U* dst=side?g[0].incoming:g[0].map;
            CU(cudaMemcpyAsync(dst,g[0].live[side],n/16,cudaMemcpyDeviceToDevice));
            CU(cudaMemcpyPeerAsync(dst+n/64,0,g[1].live[side],1,n/16));
        }
    }
};
}
