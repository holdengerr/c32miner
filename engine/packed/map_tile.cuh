#pragma once
// Split 24-bit packed endpoints again into 64 local parity maps per prefix.
// Each block owns one source cell. Oversize bins mark the final map directly.
// prefix batch size 16, up to 128 slabs in the balanced C32 configuration.
#ifndef TILE_CAP
#define TILE_CAP 1280
#endif
#ifndef TILE_THREADS
#define TILE_THREADS 512
#endif
static_assert(TILE_CAP%32==0 && TILE_CAP>=32);
static_assert(TILE_THREADS%32==0 && TILE_THREADS<=1024);
constexpr U tileBins=64, tileWords=8192;
__global__ void scatter_tile(U first,const U* counts,Buffers b,U cap,U* maps,U* tmp,U* sizes){
    __shared__ U fill[tileBins];
    U t=threadIdx.x,slab=blockIdx.x,p=blockIdx.y+first;
    if(t<tileBins) fill[t]=0;
    __syncthreads();
    U cell=slab*256+p,base=(blockIdx.y*gridDim.x+slab)*tileBins;
    U n=min(counts[cell],cap);
    for(U j=t;j<n;j+=blockDim.x){
        U q=cell*cap+j;
        uint4 a=b.e0[q];uint2 c=b.e1[q];
        U x[8]={a.x&0xffffffu,(a.x>>24)|((a.y&65535u)<<8),(a.y>>16)|((a.z&255u)<<16),a.z>>8,
                a.w&0xffffffu,(a.w>>24)|((c.x&65535u)<<8),(c.x>>16)|((c.y&255u)<<16),c.y>>8};
        #pragma unroll
        for(int m=0;m<8;++m){
            U bin=x[m]>>18,slot=atomicAdd(fill+bin,1u);
            if(slot<TILE_CAP) tmp[(base+bin)*TILE_CAP+slot]=x[m]&0x3ffffu;
            else atomicOr(maps+(p<<19)+(x[m]>>5),1u<<((x[m]&31)^1));
        }
    }
    __syncthreads();
    if(t<tileBins)sizes[base+t]=min(fill[t],U(TILE_CAP));
}
__global__ void fold_tile(U first,U slabs,const U* tmp,const U* sizes,U* maps){
    __shared__ U local[tileWords];
    U t=threadIdx.x,bin=blockIdx.x;
    U *out=maps+((first+blockIdx.y)*tileBins+bin)*tileWords;
    for(U i=t;i<tileWords;i+=blockDim.x)local[i]=out[i];
    __syncthreads();
    for(U s=0;s<slabs;s++){
        U pos=(blockIdx.y*slabs+s)*tileBins+bin;
        for(U i=t;i<sizes[pos];i+=blockDim.x){
            U x=tmp[pos*TILE_CAP+i];
            atomicOr(local+(x>>5),1u<<((x&31)^1));
        }
    }
    __syncthreads();
    for(U i=t;i<tileWords;i+=blockDim.x)out[i]=local[i];
}
