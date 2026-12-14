#pragma once
// Direct U: group endpoints into 64 KiB maps at generation. IDs need
// 26 bits within a source region. Keep endpoint + upper ID in one word,
// remaining ID bits in a separate plane only touched during emission.
#ifndef DU_CAP
#define DU_CAP 9024
#endif
namespace du15 {
constexpr U bits=19, groups=8192, regions=32, cells=groups*regions, cap=DU_CAP;
constexpr U mask=(1u<<bits)-1, words=1u<<(bits-5);
constexpr L slots=L(cells)*cap, bytes=slots*6;
static_assert(slots<(1ull<<32) && cap%32==0 && cap>0);
__device__ __forceinline__ U at(U cell,U i){
#ifdef DU_LINEAR
    return cell*cap+i;
#elif defined(DU_REGION)
    return (cell/groups)*(groups*cap)+((i>>5)*groups+(cell%groups))*32+(i&31);
#else
    return ((i>>5)*cells+cell)*32+(i&31);
#endif
}
__global__ void generate(Key k,U owner,U* data,U* counts,U* error){
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    U x=hash_ep<0>(k,id|owner,~0u);
    U cell=(id>>26)*groups+(x>>bits);
    U slot=atomicAdd(counts+cell,1u);
    if(slot>=cap){atomicExch(error,1u);return;}
    U pos=at(cell,slot);
    data[pos]=(x&mask)|(((id>>16)&1023u)<<bits);
    reinterpret_cast<unsigned short*>(data+slots)[pos]=id&65535u;
}
__device__ __forceinline__ U flag_at(U cell,U i,U pos){
#if defined(DU_SLICES) || defined(DU_REGION)
    return (cell*cap+i)>>5;
#else
    return pos>>5;
#endif
}
template<bool lookup>
__global__ void group_map(U* data,U* counts,U* map,U* flags){
    extern __shared__ U local[];
    U p=blockIdx.x,t=threadIdx.x;
    for(U j=t;j<words;j+=blockDim.x)local[j]=lookup?map[p*words+j]:0;
    __syncthreads();
    for(U src=0;src<regions;src++){
        U cell=src*groups+p,n=min(counts[cell],cap);
        for(U i=t;i<((n+31)&~31u);i+=blockDim.x){
            U pos=at(cell,i),x=i<n?(data[pos]&mask):0;
            if constexpr(lookup){
                bool keep=i<n && ((local[x>>5]>>(x&31))&1);
                U hits=__ballot_sync(~0u,keep);
                if(!(t&31))flags[flag_at(cell,i,pos)]=hits;
            }else if(i<n)atomicOr(local+(x>>5),1u<<((x&31)^1));
        }
    }
    if constexpr(!lookup){
        __syncthreads();
        for(U j=t;j<words;j+=blockDim.x)map[p*words+j]=local[j];
    }
}
__global__ void scatter_live(U* data,U* counts,U* flags,U* out){
#ifdef DU_SLICES
    U cell=blockIdx.z*groups+blockIdx.x,t=blockIdx.y*256+threadIdx.x,n=min(counts[cell],cap);
    if(t<n){
        U i=t;
#else
    U cell=blockIdx.x,t=threadIdx.x,n=min(counts[cell],cap);
    for(U i=t;i<n;i+=blockDim.x){
#endif
        U pos=at(cell,i);
        if((flags[flag_at(cell,i,pos)]>>(i&31))&1){
            U id=((cell/groups)<<26)|((data[pos]>>bits)<<16)|reinterpret_cast<unsigned short*>(data+slots)[pos];
            atomicOr(out+(id>>5),1u<<(id&31));
        }
    }
}
inline void optin(){
    CU(cudaFuncSetAttribute(group_map<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    CU(cudaFuncSetAttribute(group_map<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
}
inline void route_u(Local& a,int d,Key k){
    generate<<<1u<<23,256,0,a.stream>>>(k,U(d)<<31,reinterpret_cast<U*>(a.data),a.counts,a.fail);
    CU(cudaGetLastError());
    CU(cudaEventRecord(a.tick[1],a.stream));
    group_map<false><<<groups,1024,65536,a.stream>>>(reinterpret_cast<U*>(a.data),a.counts,a.map,a.incoming);
    CU(cudaGetLastError());
}
inline void finish_u(Local& a){
    group_map<true><<<groups,1024,65536,a.stream>>>(reinterpret_cast<U*>(a.data),a.counts,a.map,a.incoming);
    CU(cudaGetLastError());
    CU(cudaEventRecord(a.tick[4],a.stream));
#ifdef DU_SLICES
    dim3 grid(groups,(cap+255)/256,regions);
#else
    dim3 grid(cells);
#endif
    scatter_live<<<grid,256,0,a.stream>>>(reinterpret_cast<U*>(a.data),a.counts,a.incoming,a.live[0]);
    CU(cudaGetLastError());
}
}
