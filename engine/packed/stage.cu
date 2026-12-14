// CUDA first-pair experiment with 256 per-CTA queues, 16-endpoint packets.
// Build alongside packed.cu with nvcc -O3 -std=c++17 -arch=sm_70 stage.cu -o stage
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifndef BURST
#define BURST 4
#endif
#ifndef CTAS
#define CTAS 320
#endif
#ifndef CAP_PCT
#define CAP_PCT 101
#endif
static_assert(BURST>=1 && BURST<=16 && CTAS>0 && CAP_PCT>0 && CAP_PCT<=120);

template<int side> __device__ __forceinline__ U hash_ep(Key k,U i,U mask) {
    const L m=2ull*i+side;
    k.d^=m;
    #pragma unroll
    for(int j=0;j<6;j++){
        if(j==2){k.a^=m; k.c^=255;}
        round_sip(k.a,k.b,k.c,k.d);
    }
    return U(k.a^k.b^k.c^k.d)&mask;
}
__device__ __forceinline__ void mark_partner(U *map, U x) {
    atomicOr(map+(x>>5),1u<<((x&31)^1u));
}

// Each source lane emits to a bucket by its high 8 bits. The bucket owner
// alternates between its two 16-entry pages. Any overflow, partial page or
// over-capacity packet is applied to the bitset directly instead of lost.
template<int side>
__global__ void queue_stage(Key key,U base,U chunk,U mask,U shift,const U* live,
                            U* counts,uint4 *data,U cap,U* map) {
    __shared__ U queue[32][256], used[256], page[256];
    const U t=threadIdx.x;
    used[t]=0;page[t]=0;
    __syncthreads();
    const U loops=(chunk+gridDim.x*256*BURST-1)/(gridDim.x*256*BURST);
    for(U step=0;step<loops;++step){
        #pragma unroll
        for(int j=0;j<BURST;j++){
            U off=(((step*BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=chunk) continue;
            const U i=base+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
            const U x=hash_ep<side>(key,i,mask), prefix=x>>shift;
            U slot=atomicAdd(used+prefix,1u);
            if(slot<32) queue[slot^page[prefix]][prefix]=x&0xffffffu;
            else mark_partner(map,x);
        }
        __syncthreads();
        const U n=used[t],front=page[t];
        if(n>=16){
            U q=atomicAdd(counts+t,1u);
            if(q<cap){
                uint4 a,b,c;
                #pragma unroll
                for(int j=0;j<4;j++){
                    U w=queue[front+j*4][t],x=queue[front+j*4+1][t];
                    U y=queue[front+j*4+2][t],z=queue[front+j*4+3][t];
                    U l=w|(x<<24),m=(x>>8)|(y<<16),r=(y>>16)|(z<<8);
                    if(j==0){a.x=l;a.y=m;a.z=r;}
                    if(j==1){a.w=l;b.x=m;b.y=r;}
                    if(j==2){b.z=l;b.w=m;c.x=r;}
                    if(j==3){c.y=l;c.z=m;c.w=r;}
                }
                U addr=(t*cap+q)*3;
                data[addr]=a; data[addr+1]=b; data[addr+2]=c;
            }else{
                for(U j=0;j<16;++j) mark_partner(map,(t<<shift)|queue[front+j][t]);
            }
            used[t]=min(n,32u)-16; page[t]=front^16;
        }
        __syncthreads();
    }
    // The second half can be exactly full when 32 or more lanes append at once.
    for(U j=0;j<used[t];++j) mark_partner(map,(t<<shift)|queue[page[t]+j][t]);
}

__device__ __forceinline__ void consume4(U *map,U top,U a,U b,U c){
    mark_partner(map,top|(a&0xffffff));
    mark_partner(map,top|((a>>24)|((b&0xffff)<<8)));
    mark_partner(map,top|((b>>16)|((c&255)<<16)));
    mark_partner(map,top|(c>>8));
}
__global__ void consume(U prefix,U shift,const U *counts,const uint4 *data,U cap,U *map){
    const U t=prefix+blockIdx.y,top=t<<shift;
    const U j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=min(cap,counts[t])) return;
    const U addr=(t*cap+j)*3;
    const uint4 a=data[addr], b=data[addr+1], c=data[addr+2];
    consume4(map,top,a.x,a.y,a.z); consume4(map,top,a.w,b.x,b.y);
    consume4(map,top,b.z,b.w,c.x); consume4(map,top,c.y,c.z,c.w);
}
template<int side>
__global__ void qualify_ordered(Key key,U base,U mask,const U* live,const U* map,U* out){
    U id=base+blockIdx.x*blockDim.x+threadIdx.x;
    bool valid=true;
    if constexpr(side) valid=(live[id>>5]>>(id&31))&1;
    if(valid){
        U x=hash_ep<side>(key,id,mask);
        valid=(map[x>>5]>>(x&31))&1;
    }
    U bits=__ballot_sync(0xffffffffu,valid);
    if(!(id&31)) out[id>>5]=bits;
}
template<int side> void process(Key key,L n,U shift,U cap,U* live,U* counts,uint4* data,
                                 U* map,U *out,cudaEvent_t *e){
    CU(cudaMemset(counts,0,256*4));
    CU(cudaMemset(map,0,n/8));
    L chunk=std::min(1ull<<28,n);
    for(L i=0;i<n;i+=chunk)
        queue_stage<side><<<std::min(U(CTAS),U(chunk>>16)),256>>>(key,U(i),U(chunk),U(n-1),shift,live,counts,data,cap,map);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[0]));
    for(U i=0;i<256;i+=16) consume<<<dim3((cap+255)/256,16),256>>>(i,shift,counts,data,cap,map);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[1]));
    for(L i=0;i<n;i+=chunk)
        qualify_ordered<side><<<U(chunk/256),256>>>(key,U(i),U(n-1),live,map,out);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[2]));
}

#ifndef STAGE_LIBRARY
int main(int argc,char**argv){
    if(argc<6 || argc>8){
        fprintf(stderr,"usage: stage BITS K0 K1 K2 K3 [reps] [outputPrefix]\n"); return 1;
    }
    const L b=number(argv[1]), reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-8), cap=U((n>>12)*CAP_PCT/100+16);
    cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"stage device=%s bits=%llu cap=%u burst=%u allocation_bytes=%llu\n",prop.name,b,cap,U(BURST),48ull*256*cap+3*n/8+1024+8);
    U *counts=allocate<U>(256), *map=allocate<U>(n/32);
    U *u=allocate<U>(n/32), *v=allocate<U>(n/32);
    L *total=allocate<L>(1);
    auto *data=allocate<uint4>(3ull*256*cap);
    cudaEvent_t ev[7];
    for(auto &e:ev) CU(cudaEventCreate(&e));
    for(U r=0;r<reps;r++){
        CU(cudaEventRecord(ev[0]));
        process<0>(k,n,shift,cap,nullptr,counts,data,map,u,ev+1);
        process<1>(k,n,shift,cap,u,counts,data,map,v,ev+4);
        CU(cudaEventSynchronize(ev[6]));
        float ms[8];
        for(int j=0;j<6;j++) CU(cudaEventElapsedTime(ms+j,ev[j],ev[j+1]));
        CU(cudaEventElapsedTime(ms+6,ev[0],ev[3]));
        CU(cudaEventElapsedTime(ms+7,ev[0],ev[6]));
        auto cnt=[&](U* data){
            CU(cudaMemset(total,0,8));
            pop<<<1024,256>>>(data,n/32,total);
            CU(cudaGetLastError());
            L result; CU(cudaMemcpy(&result,total,8,cudaMemcpyDeviceToHost));
            return result;
        };
        L uc=cnt(u), vc=cnt(v);
        printf("{\"bits\":%llu,\"rep\":%u,\"burst\":%u,\"ctas\":%u,\"u_count\":%llu,\"v_count\":%llu,\"scatter_u_ms\":%.4f,\"bitmap_u_ms\":%.4f,\"replay_u_ms\":%.4f,\"scatter_v_ms\":%.4f,\"bitmap_v_ms\":%.4f,\"replay_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",b,r,U(BURST),U(CTAS),uc,vc,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7]);
        fflush(stdout);
    }
    if(argc>7){
        for(int side=0;side<2;side++){
            char path[4096]; int len=snprintf(path,sizeof(path),"%s.%c.bin",argv[7],side?'v':'u');
            if(len<0||len>=int(sizeof(path))) return 5;
            FILE *f=fopen(path,"wb");
            if(!f){perror(path);return 5;}
            std::vector<U> h(1<<20);
            for(L j=0;j<n/32;j+=h.size()){
                size_t span=size_t(std::min<L>(n/32-j,h.size()));
                CU(cudaMemcpy(h.data(),(side?v:u)+j,span*4,cudaMemcpyDeviceToHost));
                if(fwrite(h.data(),4,span,f)!=span) return 5;
            }
            if(fclose(f)) return 5;
        }
    }
    for(auto e:ev) CU(cudaEventDestroy(e));
    CU(cudaFree(counts));  CU(cudaFree(map)); CU(cudaFree(u));
    CU(cudaFree(v)); CU(cudaFree(total)); CU(cudaFree(data)); return 0;
}






#endif
