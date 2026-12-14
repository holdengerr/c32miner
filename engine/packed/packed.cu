#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <vector>
#include <algorithm>

using U = unsigned;
using L = unsigned long long;
static_assert(sizeof(U)==4 && sizeof(L)==8, "wrong integer width");
struct Key { L a,b,c,d; };
#define CU(x) do {cudaError_t err=(x); if(err!=cudaSuccess){fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(err)); exit(2);}}while(0)
#define HD __host__ __device__ __forceinline__
HD L rol(L v, int n) {return (v<<n)|(v>>(64-n));}
HD void round_sip(L &a,L &b,L &c,L &d){
    a+=b; c+=d; b=rol(b,13)^a; d=rol(d,16)^c;
    a=rol(a,32); c+=b; a+=d;
    b=rol(b,17)^c; d=rol(d,21)^a; c=rol(c,32);
}
HD U endpoint(Key k,U id){
    const L m=2ull*id;
    k.d^=m;
    round_sip(k.a,k.b,k.c,k.d);
    round_sip(k.a,k.b,k.c,k.d);
    k.a^=m; k.c^=255;
    #pragma unroll
    for(int i=0;i<4;i++) round_sip(k.a,k.b,k.c,k.d);
    return U(k.a^k.b^k.c^k.d);
}

// A cell is one endpoint prefix and one of 256 ID slabs.
// Atomic decrement converts exclusive end cursors to start offsets.
template<bool Scatter>
__global__ void visit(Key k, L start, L n, U slabBits,U nPrefix,U begin,U local,
                      U *cursor,const L *bases,U *packed,unsigned char *hi){

    for(L i=start+L(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=L(gridDim.x)*blockDim.x){
        const U id=U(i), x=endpoint(k,id);
        const U p=((x>>16)&(nPrefix-1))-begin;
        if(p>=local) continue;
        U *cell=cursor+p*256+(id>>slabBits);
        if constexpr(Scatter){ const U loMask=(1u<<slabBits)-1;
            const L slot=bases[p]+(atomicSub(cell,1u)-1u);
            packed[slot]=(x<<16)|(id&loMask&0xffff);
            hi[slot]=(unsigned char)((id&loMask)>>16);
        }else atomicAdd(cell,1u);
    }
}

__global__ void directory(U *cursor, L *bases, L *total, U *counts){
    const U tid=threadIdx.x,lane=tid&31,warp=tid>>5,p=blockIdx.x;
    __shared__ U sums[8];
    const U slot=p*256+tid;
    U v=cursor[slot];
    #pragma unroll
    for(int k=1;k<32;k*=2){
        U other=__shfl_up_sync(0xffffffffu,v,k);
        if(lane>=U(k)) v+=other;
    }
    if(lane==31) sums[warp]=v;
    __syncthreads();
    L end=v;
    for(U j=0;j<warp;j++) end+=sums[j];
    cursor[slot]=U(end);
    if(tid==255){
        counts[p]=U(end);
        bases[p]=atomicAdd(total,end>0xffffffffull?end+1:end);
    }
}

__global__ void qualify(const U *cursor, const L *bases,const U *counts,
                        const U *packed, const unsigned char *hi, U slabBits, U *live, U start){
    __shared__ U present[2048];
    const U tid=threadIdx.x, p=start+blockIdx.x;
    const L base=bases[p];
    for(U j=tid;j<2048;j+=blockDim.x) present[j]=0;
    __syncthreads();
    for(L j=tid;j<counts[p];j+=blockDim.x){
        U x=packed[base+j]>>16;
        atomicOr(&present[x>>5],1u<<(x&31));
    }
    __syncthreads();
    // One warp walks one source slab. No per-record owner or search needed.
    for(U slab=tid>>5;slab<256;slab+=blockDim.x>>5){
        const U lo=cursor[p*256+slab];
        const U end=slab==255 ? counts[p]:cursor[p*256+slab+1];
        for(L j=L(lo)+(tid&31);j<end;j+=32){
            U v=packed[base+j], x=(v>>16)^1u;
            if((present[x>>5]>>(x&31))&1){
                U id=(slab<<slabBits)|(U(hi[base+j])<<16)|(v&0xffff);
                atomicOr(live+(id>>5),1u<<(id&31));
            }
        }
    }
}

__global__ void pop(const U *live,L words,L *out){
    L v=0;
    for(L j=L(blockDim.x)*blockIdx.x+threadIdx.x;j<words;j+=L(gridDim.x)*blockDim.x)
        v+=__popc(live[j]);
    for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
    if((threadIdx.x&31)==0) atomicAdd(out,v);
}
template<typename T> T *allocate(L n){
    T *p; CU(cudaMalloc((void**)&p,n*sizeof(T))); return p;
}
L number(const char *s,int base=10){
    char *e=nullptr; errno=0;
    L v=strtoull(s,&e,base);
    if(errno||*s=='-'||!*s||!e||*e){fprintf(stderr,"invalid number %s\n",s);exit(1);}
    return v;
}
#ifndef C32_PACKED_LIBRARY
int main(int argc,char**argv){
    if(argc<6 || argc>9){
        fprintf(stderr,"usage: packed_u BITS K0 K1 K2 K3 [batches] [reps] [output.u32]\n");
        return 1;
    }
    L b=number(argv[1]);
    if(b<16||b>32) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U prefixes=U(n>>16), slabBits=U(b-8);
    L batchN=argc>6?number(argv[6]):(b==32?2:1);
    L reps=argc>7?number(argv[7]):1;
    if(!batchN || batchN>prefixes || prefixes%batchN || !reps || reps>1000000) return 1;
    const U local=U(prefixes/batchN), cells=local*256;
    const L capacity=std::min(n,n/batchN+(n/batchN)/32+4096);
    const L bytes=5*capacity+4ull*cells+12ull*local+8+n/8;
    cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
    const U blocks=prop.multiProcessorCount*32; const L step=std::min(n,1ull<<26);
    fprintf(stderr,"packed_u device=%s bits=%llu batches=%llu allocation_bytes=%llu\n",prop.name,b,batchN,bytes);
    U *cursor=allocate<U>(cells), *counts=allocate<U>(local), *live=allocate<U>(n/32);
    L *bases=allocate<L>(local), *total=allocate<L>(1);
    U *packed=allocate<U>(capacity);
    auto *hi=allocate<unsigned char>(capacity);
    cudaEvent_t ev[5];
    for(auto &e:ev) CU(cudaEventCreate(&e));
    for(U r=0;r<reps;r++){
        double ms[4]={};
        auto start=std::chrono::steady_clock::now();
        CU(cudaMemset(live,0,n/8));
        L accounted=0;
        for(U p=0;p<prefixes;p+=local){
            CU(cudaEventRecord(ev[0]));
            CU(cudaMemset(cursor,0,4ull*cells));
            CU(cudaMemset(total,0,8));
            for(L i=0;i<n;i+=step) visit<false><<<blocks,256>>>(k,i,i+step,slabBits,prefixes,p,local,cursor,bases,packed,hi);
            CU(cudaGetLastError());
            CU(cudaEventRecord(ev[1]));
            directory<<<local,256>>>(cursor,bases,total,counts);
            CU(cudaGetLastError());
            L used=0;
            CU(cudaMemcpy(&used,total,8,cudaMemcpyDeviceToHost));
            if(used>capacity){
                fprintf(stderr,"batch %u has %llu records (limit %llu), increase batches\n",p/local,used,capacity);
                return 3;
            }
            accounted+=used;
            CU(cudaEventRecord(ev[2]));
            for(L i=0;i<n;i+=step) visit<true><<<blocks,256>>>(k,i,i+step,slabBits,prefixes,p,local,cursor,bases,packed,hi);
            CU(cudaGetLastError());
            CU(cudaEventRecord(ev[3]));
            for(U i=0;i<local;i+=1024) qualify<<<std::min(1024u,local),256>>>(cursor,bases,counts,packed,hi,slabBits,live,i);
            CU(cudaGetLastError());
            CU(cudaEventRecord(ev[4]));
            CU(cudaEventSynchronize(ev[4]));
            for(int j=0;j<4;j++){float t; CU(cudaEventElapsedTime(&t,ev[j],ev[j+1]));ms[j]+=t;}
        }
        if(accounted!=n){fprintf(stderr,"accounting mismatch\n");return 4;}
        double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        CU(cudaMemset(total,0,8));
        pop<<<blocks,256>>>(live,n/32,total);
        CU(cudaGetLastError());
        L survivors=0; CU(cudaMemcpy(&survivors,total,8,cudaMemcpyDeviceToHost));
        printf("{\"bits\":%llu,\"batches\":%llu,\"rep\":%u,\"input\":%llu,\"survivors\":%llu,\"count_ms\":%.4f,\"directory_ms\":%.4f,\"scatter_ms\":%.4f,\"qualify_ms\":%.4f,\"u_ms\":%.4f}\n",
               b,batchN,r,n,survivors,ms[0],ms[1],ms[2],ms[3],elapsed);
        fflush(stdout);
    }
    if(argc>8){
        FILE *f=fopen(argv[8],"wb");
        if(!f){perror(argv[8]);return 5;}
        std::vector<U> h(1<<20);
        for(L j=0;j<n/32;j+=h.size()){
            size_t span=size_t(std::min<L>(n/32-j,h.size()));
            CU(cudaMemcpy(h.data(),live+j,span*4,cudaMemcpyDeviceToHost));
            if(fwrite(h.data(),4,span,f)!=span) return 5;
        }
        if(fclose(f)) return 5;
    }
    for(auto e:ev) CU(cudaEventDestroy(e));
    CU(cudaFree(cursor)); CU(cudaFree(counts)); CU(cudaFree(live)); CU(cudaFree(bases));
    CU(cudaFree(total)); CU(cudaFree(packed)); CU(cudaFree(hi)); return 0;
}
#endif
