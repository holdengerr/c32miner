#pragma once
// C32 alternate sparse trim. All natural IDs in a share one graph/key.
// Caller supplies 1,360,000,000 uint32 slots in b and >=256 sizes.
// count/overflowed must be zero at entry. Discard outputs on overflow.
#ifndef ALT_BATCH
#define ALT_BATCH 16
#endif
#ifndef ALT_BURST
#define ALT_BURST 4
#endif
#ifndef ALT_CTAS
#define ALT_CTAS 320
#endif
namespace alt_sparse {
constexpr U batch=ALT_BATCH, burst=ALT_BURST;
static_assert(batch>0 && 256%batch==0 && burst>0 && burst<=16 && ALT_CTAS>0);
constexpr U map_words=1u<<19, low_mask=0xffffffu;
constexpr U cap=(1360000000u-batch*map_words)/256;

// Reserve the whole packet once. Full pages take the aligned uint4 path.
// CTA tails and queue overflow records use the same counter so no sentinel
// can collide with a legitimate 32-bit natural ID.
__device__ __forceinline__ void one(U* dest,U* sizes,U* fail,U p,U stride,U i){
    U j=atomicAdd(sizes+p,1u);
    if(j<stride)dest[p*stride+j]=i;
    else atomicExch(fail,1u);
}
__global__ void stage(Key key,U side,U n,const U* src,U* dest,U stride,U* sizes,U* fail){
    __shared__ U q[32][256], used[256], page[256];
    U t=threadIdx.x;
    used[t]=page[t]=0;
    __syncthreads();
    U step=gridDim.x*256*burst;
    for(U base=0;base<n;base+=step){
        #pragma unroll
        for(int r=0;r<int(burst);++r){
            U j=base+((r*gridDim.x+blockIdx.x)<<8)+t;
            if(j<n){
                U i=src[j],p=ep(key,2ull*i+side,~0u)>>24;
                U off=atomicAdd(used+p,1u);
                if(off<32)q[off^page[p]][p]=i;
                else one(dest,sizes,fail,p,stride,i);
            }
        }
        __syncthreads();
        U len=used[t],front=page[t];
        if(len>=16){
            U start=atomicAdd(sizes+t,16u);
            if(start+16<=stride){
                U* d=dest+t*stride+start;
                if(!((t*stride+start)&3)){
                    #pragma unroll
                    for(int r=0;r<16;r+=4){
                        reinterpret_cast<uint4*>(d)[r/4]=make_uint4(
                            q[front+r][t],q[front+r+1][t],q[front+r+2][t],q[front+r+3][t]);
                    }
                }else{
                    #pragma unroll
                    for(int r=0;r<16;++r)d[r]=q[front+r][t];
                }
            }else atomicExch(fail,1u);
            used[t]=min(len,32u)-16;
            page[t]=front^16u;
        }
        __syncthreads();
    }
    U left=used[t];
    if(left){
        U start=atomicAdd(sizes+t,left);
        if(start+left<=stride){
            for(U r=0;r<left;++r)dest[t*stride+start+r]=q[page[t]+r][t];
        }else atomicExch(fail,1u);
    }
}

template<bool Select>
__global__ void pass(Key key,U side,U first,const U* sizes,const U* ids,U stride,
                     U* maps,U* out,U* total){
    U p=first+blockIdx.y;
    U j=blockIdx.x*256+threadIdx.x;
    U n=sizes[p];
    if(n>stride)return;
    U *map=maps+blockIdx.y*map_words;
    if((j&~31u)>=n)return;
    U i=j<n?ids[p*stride+j]:0;
    U x=ep(key,2ull*i+side,low_mask);
    if constexpr(!Select){
        if(j<n)mark(map,x);
    }else{
        U lane=threadIdx.x&31;
        bool keep=j<n && pair_found(map,x);
        U flags=__ballot_sync(~0u,keep);
        if(flags){
            U start=lane==0?atomicAdd(total,__popc(flags)):0;
            start=__shfl_sync(~0u,start,0);
            if(keep)out[start+__popc(flags&((1u<<lane)-1))]=i;
        }
    }
}
}
inline void alternate(Key k,U side,U n,U* a,U* b,U* count,U* overflowed,U* sizes){
    namespace alt=alt_sparse;
    CK(cudaMemset(sizes,0,256*sizeof(U)));
    if(!n)return;
    double mu=double(n)/256;
    U stride=std::min(alt::cap,(U(mu+12*std::sqrt(mu)+128)+31u)&~31u);
    U blocks=std::min(U(ALT_CTAS),std::max(1u,n>>15));
    alt::stage<<<blocks,256>>>(k,side,n,a,b,stride,sizes,overflowed);
    CK(cudaGetLastError());
    U* maps=b+256*stride;
    dim3 grid((stride+255)/256,alt::batch);
    for(U p=0;p<256;p+=alt::batch){
        CK(cudaMemset(maps,0,alt::batch*alt::map_words*sizeof(U)));
        alt::pass<false><<<grid,256>>>(k,side,p,sizes,b,stride,maps,a,count);
        alt::pass<true><<<grid,256>>>(k,side,p,sizes,b,stride,maps,a,count);
        CK(cudaGetLastError());
    }
}
