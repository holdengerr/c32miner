// Exact Cuckatoo UV benchmark. One aligned ID word per warp.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
using U=unsigned;
using L=unsigned long long;
struct Key { L a,b,c,d; };
#if defined(FAST_ROUTE) || defined(FAST_SPARSE)
#include "../packed/fast_ep.cuh"
#endif
struct Stats { L count,sum,x; };
#define CK(call) do{auto err=(call); if(err!=cudaSuccess) throw std::runtime_error(std::string(#call)+" "+cudaGetErrorString(err));}while(0)

__device__ __forceinline__ L rol(L v,int n){return (v<<n)|(v>>(64-n));}
__device__ __forceinline__ U ep(Key k,L m,U mask){
#ifdef FAST_SPARSE
    return fast_message(fast_ep_prepare(k),m,mask);
#else
    k.d^=m;
    #pragma unroll
    for(int j=0;j<6;++j){
        if(j==2){ k.a^=m; k.c^=255ull; }
        k.a+=k.b; k.c+=k.d;
        k.b=rol(k.b,13)^k.a; k.d=rol(k.d,16)^k.c;
        k.a=rol(k.a,32);
        k.c+=k.b; k.a+=k.d;
        k.b=rol(k.b,17)^k.c; k.d=rol(k.d,21)^k.a;
        k.c=rol(k.c,32);
    }
    return U(k.a^k.b^k.c^k.d)&mask;
#endif
}
__device__ __forceinline__ U id(U base){return base+blockIdx.x*blockDim.x+threadIdx.x;}
__device__ __forceinline__ void mark(U* p,U x){atomicOr(p+(x>>5),1u<<(x&31));}
__device__ __forceinline__ bool pair_found(const U* p,U x){return (p[x>>5]>>((x&31)^1))&1;}
__device__ __forceinline__ void save(U* out,U i,bool keep){
    U v=__ballot_sync(0xffffffffu,keep);
    if(!(i&31)) out[i>>5]=v;
}
__global__ void mark_u(Key k,U base,U mask,U* up){
    U i=id(base);
    mark(up,ep(k,2ull*i,mask));
}
// Fuse U qualification with V presence. Input U map is immutable here.
__global__ void u_to_v(Key k,U base,U mask,const U* up,U* u,U* vp){
    U i=id(base);
    bool keep=pair_found(up,ep(k,2ull*i,mask));
    save(u,i,keep);
    if(keep) mark(vp,ep(k,2ull*i+1,mask));
}
__global__ void trim_v(Key k,U base,U mask,const U* vp,const U* u,U* v){
    U i=id(base);
    bool keep=(u[i>>5]>>(i&31))&1;
    if(keep) keep=pair_found(vp,ep(k,2ull*i+1,mask));
    save(v,i,keep);
}
__global__ void digest(const U* p,U words,Stats* d){
    L n=0,s=0,x=0;
    for(U j=id(0);j<words;j+=gridDim.x*blockDim.x){
        U bits=p[j]; n+=__popc(bits);
        while(bits){
            U i=j*32+(__ffs(bits)-1); s+=i; x^=i;
            bits&=bits-1;
        }
    }
    for(int j=16;j;j>>=1){
        n+=__shfl_down_sync(~0u,n,j);
        s+=__shfl_down_sync(~0u,s,j);
        x^=__shfl_down_sync(~0u,x,j);
    }
    if(!(threadIdx.x&31)){
        atomicAdd(&d->count,n); atomicAdd(&d->sum,s); atomicXor(&d->x,x);
    }
}
Stats summarize(U* p,U words,Stats* d){
    CK(cudaMemset(d,0,sizeof(Stats)));
    digest<<<1024,256>>>(p,words,d);
    CK(cudaGetLastError());
    Stats s;
    CK(cudaMemcpy(&s,d,sizeof(s),cudaMemcpyDeviceToHost));
    return s;
}
void dump(std::string name,U* p,size_t bytes){
    FILE* f=fopen(name.c_str(),"wb");
    if(!f) throw std::runtime_error(name);
    unsigned char buf[65536];
    for(size_t i=0;i<bytes;i+=sizeof(buf)){
        auto n=std::min(sizeof(buf),bytes-i);
        CK(cudaMemcpy(buf,reinterpret_cast<unsigned char*>(p)+i,n,cudaMemcpyDeviceToHost));
        if(fwrite(buf,1,n,f)!=n) throw std::runtime_error("short write");
    }
    if(fclose(f)) throw std::runtime_error("close failed");
}
L parse(std::string s,int base,L lo,L hi){
    size_t end=0;
    L n=std::stoull(s,&end,base);
    if(s.find_first_of("+- \r\t\n")!=std::string::npos || end!=s.size() || n<lo || n>hi)
        throw std::runtime_error("invalid argument "+s);
    return n;
}
int main(int argc,char** argv) try {
    if(argc<6 || argc>9) throw std::runtime_error("uv BITS(8..32) K0 K1 K2 K3 [runs=1] [device=0] [dumpPrefix]");
    int bits=int(parse(argv[1],10,8,32));
    Key k{parse(argv[2],16,0,~0ull),parse(argv[3],16,0,~0ull),parse(argv[4],16,0,~0ull),parse(argv[5],16,0,~0ull)};
    int runs=argc>6?int(parse(argv[6],10,1,100000)):1;
    int dev=argc>7?int(parse(argv[7],10,0,65535)):0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop,dev));
    L edges=1ull<<bits;
    U mask=U(edges-1),words=U(edges/32);
    size_t bytes=words*sizeof(U);
    U *up,*vp,*u,*v;
    Stats* d;
    CK(cudaMalloc(&up,bytes)); CK(cudaMalloc(&vp,bytes));
    CK(cudaMalloc(&u,bytes)); CK(cudaMalloc(&v,bytes));
    CK(cudaMalloc(&d,sizeof(Stats)));
    cudaEvent_t e[5];
    for(auto& event:e) CK(cudaEventCreate(&event));
    // Bounded launches for GPUs driving displays.
    L chunk=std::min(edges,1ull<<26);
    U blocks=U(chunk/256);
    for(int run=0;run<runs;run++){
        CK(cudaEventRecord(e[0]));
        CK(cudaMemset(up,0,bytes)); CK(cudaMemset(vp,0,bytes));
        CK(cudaEventRecord(e[1]));
        for(L i=0;i<edges;i+=chunk) mark_u<<<blocks,256>>>(k,U(i),mask,up);
        CK(cudaGetLastError()); CK(cudaEventRecord(e[2]));
        for(L i=0;i<edges;i+=chunk) u_to_v<<<blocks,256>>>(k,U(i),mask,up,u,vp);
        CK(cudaGetLastError()); CK(cudaEventRecord(e[3]));
        for(L i=0;i<edges;i+=chunk) trim_v<<<blocks,256>>>(k,U(i),mask,vp,u,v);
        CK(cudaGetLastError()); CK(cudaEventRecord(e[4]));
        CK(cudaEventSynchronize(e[4]));
        float ms[5];
        for(int j=0;j<4;j++) CK(cudaEventElapsedTime(&ms[j],e[j],e[j+1]));
        CK(cudaEventElapsedTime(&ms[4],e[0],e[4]));
        Stats a=summarize(u,words,d),b=summarize(v,words,d);
        printf(R"({"gpu":"%s","device":%d,"bits":%d,"run":%d,"clear_ms":%.6f,"mark_u_ms":%.6f,"u_to_v_ms":%.6f,"trim_v_ms":%.6f,"uv_ms":%.6f,"u":{"count":%llu,"sum":%llu,"xor":%llu},"v":{"count":%llu,"sum":%llu,"xor":%llu}})" "\n",
          prop.name,dev,bits,run,ms[0],ms[1],ms[2],ms[3],ms[4],a.count,a.sum,a.x,b.count,b.sum,b.x);
        fflush(stdout);
    }
    if(argc==9){
        dump(std::string(argv[8])+".u.bin",u,bytes);
        dump(std::string(argv[8])+".v.bin",v,bytes);
    }
    for(auto event:e) CK(cudaEventDestroy(event));
    CK(cudaFree(d)); CK(cudaFree(v)); CK(cudaFree(u)); CK(cudaFree(vp)); CK(cudaFree(up));
    return 0;
} catch(const std::exception& e){
    fprintf(stderr,"uv: %s\n",e.what()); return 1;
}
