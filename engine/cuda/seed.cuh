#pragma once
// Fused C32 V1-survival bitmap -> routed U2 IDs. Include after hybrid.cu.
// Use seed(v,b,sizes,stride,error,k) in place of both unpack and first route.
// If v is inside b, copy it to a first. The first chain_forward may overwrite
// a again once seed finishes in the same stream. Check sticky *error normally.
#ifndef SEED_PACK
#define SEED_PACK 1
#endif
#ifndef SEED_THREADS
#define SEED_THREADS 256
#endif
#ifndef SEED_CHUNK_LOG
#define SEED_CHUNK_LOG 22
#endif
#ifdef PACK27
#include "record27.cuh"
#endif
#ifdef WIDE26
#if !defined(PAIRED) || !defined(CACHE_FROM) || GROUP_BITS!=13 || defined(SEED_PRIVATE) || defined(CARRY_END) || defined(SPLIT_SEED) || !defined(LOCAL_COUNTS)
#error "WIDE26 requires ordinary paired local-count seed, 13-bit groups and cache"
#endif
#include "seed26.cuh"
#endif
#ifdef MIX54
#include "mixed54.cuh"
#endif
namespace c32seed {
constexpr U domain_words=1u<<27, step=1u<<SEED_CHUNK_LOG;
static_assert(SEED_THREADS>=32 && SEED_THREADS<=1024 && SEED_THREADS%32==0);
static_assert(SEED_CHUNK_LOG>=10 && SEED_CHUNK_LOG<=27 && step%SEED_THREADS==0);

#ifdef SEED_PRIVATE
// One persistent worker per SM on the 80-SM V100. Each worker owns a
// disjoint stripe of every prefix; overflow uses the original global tail.
// If any stripe has holes, discard the entire attempt and replay from V1.
static_assert(GROUP_BITS==13 && SEED_THREADS==256);
constexpr U workers=80, quota=SEED_PRIVATE;
static_assert(SEED_PRIVATE>0 && quota%8==0 && L(workers)*quota<=scratch/buckets);
constexpr U reserved=workers*quota;

__global__ void init_private(U* sizes){
    for(U p=threadIdx.x+blockIdx.x*blockDim.x;p<buckets;p+=gridDim.x*blockDim.x)
        sizes[p]=reserved;
}

__global__ void private_scatter(const U* v,U* b,U* sizes,U stride,U* error,Key k,
                                const U* remote,U boundary){
    __shared__ U counts[buckets];
    __shared__ unsigned short offsets[SEED_THREADS*32];
    const U t=threadIdx.x, lane=t&31;
    for(U p=t;p<buckets;p+=SEED_THREADS)counts[p]=0;
    __syncthreads();
    auto* local=offsets+(t>>5)*1024;
    // The final partial grid contains whole CTAs and therefore whole warps.
    for(U j=blockIdx.x*SEED_THREADS+t;j<domain_words;j+=workers*SEED_THREADS){
#ifdef SPLIT_SEED
        U bits=j<boundary?v[j]:remote[j-boundary];
#else
        U bits=v[j];
#endif
        const U first=(j&~31u)<<5;
        U length=__popc(bits), end=length;
        #pragma unroll
        for(int shift=1;shift<32;shift*=2){
            U previous=__shfl_up_sync(~0u,end,shift);
            if(lane>=U(shift))end+=previous;
        }
        U at=end-length, total=__shfl_sync(~0u,end,31);
        while(bits){
            local[at++]=static_cast<unsigned short>(lane*32+__ffs(bits)-1);
            bits&=bits-1;
        }
        __syncwarp();
        for(U r=lane;r<total;r+=32){
            U i=first+local[r];
            U p=ep(k,2ull*i,~0u)>>lb;
            U q=atomicAdd(counts+p,1u);
            // Interleave eight-ID sectors so all workers advance together.
            U slot=q<quota ? ((q>>3)*workers+blockIdx.x)*8+(q&7)
                           : atomicAdd(sizes+p,1u);
            if(slot<stride)b[locate(p,slot)]=i;
            else atomicOr(error,2u);
        }
        // No lane may refill this warp's offsets while a peer still reads.
        __syncwarp();
    }
    __syncthreads();
    bool incomplete=false;
    for(U p=t;p<buckets;p+=SEED_THREADS)incomplete|=counts[p]<quota;
    if(__syncthreads_or(incomplete) && t==0)atomicOr(error,2u);
}
#endif

#ifdef SHARDS53
#if !defined(PAIRED) || defined(SEED_PRIVATE) || defined(PACK27) || defined(WIDE26) || defined(SEED_PIPE)
#error "SHARDS53 needs the narrow paired seed"
#endif
static_assert(buckets==8192 && (SHARDS53==2 || SHARDS53==4));
constexpr U reserved53=147456, quota53=reserved53/SHARDS53;
// Write the combined size only when the private ranges have no holes.
// If any range is short, exclude that bucket and fail the graph.
__global__ void finish53(U *sizes,U stride,U *error){
    U p=threadIdx.x+blockIdx.x*blockDim.x;
    U n=sizes[p]+reserved53;
    bool good=n<=stride;
    #pragma unroll
    for(U i=1;i<=SHARDS53;i++)good&=sizes[i*buckets+p]>=quota53;
    if(!good)atomicOr(error,1u);
    sizes[p]=good?n:0;
}
#endif
#ifdef EVEN53
#if !defined(PAIRED) || defined(SHARDS53) || defined(SEED_PIPE) || defined(WIDE26) || defined(PACK27) || defined(SEED_PRIVATE)
#error "EVEN53 requires plain paired seed"
#endif
static_assert(EVEN53>=0 && EVEN53<=2);
// Two writers own alternating slots. Only surplus IDs past the combined
// end move into holes of the shorter parity. Sources and targets disjoint.
__global__ void close53(U *sizes,U *b,U stride,U *error){
    U p=blockIdx.x;
    U a=sizes[p],d=sizes[p+buckets];
    __syncthreads(); // all readers finish before publishing the dense size
    bool good=a<=(stride+1)/2 && d<=stride/2;
    if(!threadIdx.x){
        sizes[p]=good?a+d:0;
        if(!good)atomicOr(error,1u);
    }
    if(!good)return;
    U parity=d>a;
    U end=max(a,d),start=min(a,d);
    U moves=(end-start+parity)/2;
    for(U j=threadIdx.x;j<moves;j+=blockDim.x){
        U from=2*(end-1-j)+parity,to=2*(start+j)+(parity^1);
        b[locate(p,to)]=b[locate(p,from)];
    }
}
#endif
__device__ __forceinline__ void deposit(U i,U* b,U* sizes,U stride,U* error,Key k
#ifdef SEED64
    ,Block64 prepared
#endif
){
#ifdef SEED64
#if !SEED_PACK || defined(TILE53) || defined(SEED_PIPE) || defined(SEED_PRIVATE) || !defined(FAST_SPARSE)
#error "SEED64 requires the ordinary warp-packed seed"
#endif
    U full=block64<SEED64>(prepared,i&1023u,~0u);
#else
    U full=ep(k,2ull*i,~0u);
#endif
    U prefix=full>>lb;
#ifdef EVEN53
    U parity=(EVEN53==0?blockIdx.x:EVEN53==1?threadIdx.x:threadIdx.x>>5)&1;
    U slot=2*atomicAdd(sizes+parity*buckets+prefix,1u)+parity;
#elif defined(SHARDS53)
    U shard=blockIdx.x&(SHARDS53-1);
    U offset=atomicAdd(sizes+(1+shard)*buckets+prefix,1u);
    U slot=offset<quota53 ? shard*quota53+offset : reserved53+atomicAdd(sizes+prefix,1u);
#else
    U slot=atomicAdd(sizes+prefix,1u);
#endif
#ifdef MIX54
    if(slot<stride)mixed54::write(b,prefix,slot,i,full&lm);
#elif defined(PACK27)
    if(slot<stride)record27::put(b,locate(prefix,slot),stride*buckets,i,full);
#elif defined(WIDE26)
    if(slot<stride)reinterpret_cast<uint2*>(b)[locate(prefix,slot)]=make_uint2(i,full&lm);
#else
    if(slot<stride)b[locate(prefix,slot)]=i;
#endif
    else atomicExch(error,1u);
}

__global__ void scatter(const U* v,U* b,U* sizes,U stride,U* error,Key k,U base,const U* remote=nullptr,U boundary=0){
    const U j=base+blockIdx.x*blockDim.x+threadIdx.x;
#ifdef SPLIT_SEED
    U bits=j<boundary?v[j]:remote[j-boundary];
#else
    U bits=v[j];
#endif
#if SEED_PACK
    // A warp consumes exactly 1024 consecutive possible natural IDs.
    // A shared 10-bit offset stored in uint16 saves 2x shared memory.
    // Avoid truncating a full 1024-bit word group or the final 0xffffffff ID.
#ifdef TILE53
#if defined(SEED_BYTE) || !SEED_PACK
#error "Use ordinary seed offsets for TILE53"
#endif
    constexpr U cap53=TILE53;
    static_assert(cap53>0 && cap53<=1024);
#else
    constexpr U cap53=1024;
#endif
#ifdef SEED_BYTE
    __shared__ unsigned char offsets[SEED_THREADS/32*cap53];
#elif defined(WORD53)
    __shared__ U offsets[SEED_THREADS/32*cap53];
#else
    __shared__ unsigned short offsets[SEED_THREADS/32*cap53];
#endif
    const U lane=threadIdx.x&31, first=(j&~31u)<<5;
    auto* local=offsets+(threadIdx.x>>5)*cap53;
    U length=__popc(bits), end=length;
    #pragma unroll
    for(int shift=1;shift<32;shift*=2){
        U previous=__shfl_up_sync(~0u,end,shift);
        if(lane>=U(shift))end+=previous;
    }
    U at=end-length;
    U total=__shfl_sync(~0u,end,31);
#ifdef TILE53
    // Uniform warp fallback before writing offsets. Every set bit is sent.
    if(total>cap53){
        while(bits){
            deposit((j<<5)+(__ffs(bits)-1),b,sizes,stride,error,k);
            bits&=bits-1;
        }
        return;
    }
#endif
#ifdef SEED_BYTE
    // Each quarter spans 256 natural IDs. The inclusive prefix counts
    // identify the quarter even if several consecutive quarters are empty.
    const U a=__shfl_sync(~0u,end,7),b1=__shfl_sync(~0u,end,15),c=__shfl_sync(~0u,end,23);
    auto expand=[&](U pos){return first+local[pos]+256u*((pos>=a)+(pos>=b1)+(pos>=c));};
#else
    auto expand=[&](U pos){return first+local[pos];};
#endif
    while(bits){
        local[at++]=static_cast<unsigned short>(lane*32+__ffs(bits)-1);
        bits&=bits-1;
    }
    __syncwarp();
    U r=lane;
#ifdef SEED_PIPE
    static_assert(SEED_PIPE>=2 && SEED_PIPE<=4);
    // Reserve independent slots before consuming any returned offset.
    // The ordinary loop below handles the partial final tile.
    for(;r-lane+32*SEED_PIPE<=total;r+=32*SEED_PIPE){
        U id[SEED_PIPE],prefix[SEED_PIPE],slot[SEED_PIPE],full[SEED_PIPE];
        #pragma unroll
        for(int h=0;h<SEED_PIPE;h++){
            id[h]=expand(r+h*32);
            full[h]=ep(k,2ull*id[h],~0u);
            prefix[h]=full[h]>>lb;
            slot[h]=atomicAdd(sizes+prefix[h],1u);
        }
        #pragma unroll
        for(int h=0;h<SEED_PIPE;h++){
#ifdef PACK27
            if(slot[h]<stride)record27::put(b,locate(prefix[h],slot[h]),stride*buckets,id[h],full[h]);
#elif defined(WIDE26)
            if(slot[h]<stride)reinterpret_cast<uint2*>(b)[locate(prefix[h],slot[h])]=make_uint2(id[h],full[h]&lm);
#else
            if(slot[h]<stride)b[locate(prefix[h],slot[h])]=id[h];
#endif
            else atomicExch(error,1u);
        }
    }
#endif
#ifdef SEED64
    // Every ID expanded by this warp has the same upper 22 bits.
    const auto prepared=prepare64<SEED64>(k,L(first)<<1);
    for(;r<total;r+=32)
        deposit(expand(r),b,sizes,stride,error,k,prepared);
#else
    for(;r<total;r+=32)
        deposit(expand(r),b,sizes,stride,error,k);
#endif
#else
    // Control path uses one lane per word, no shared storage or collectives.
    while(bits){
        U i=(j<<5)+(__ffs(bits)-1);
        deposit(i,b,sizes,stride,error,k);
        bits&=bits-1;
    }
#endif
}
}
inline void seed(U* v,U* b,U* sizes,U stride,U* error,Key k,U* second=nullptr,U boundary=0){
    if(!stride || stride%STRIPE || L(stride)*buckets>scratch)
        throw std::runtime_error("invalid seed stride");
#ifdef SPLIT_SEED
    if(!second || !boundary || boundary>=c32seed::domain_words)throw std::runtime_error("missing peer half");
#endif
    const auto input=reinterpret_cast<uintptr_t>(v), out=reinterpret_cast<uintptr_t>(b);
#ifdef PACK27
    constexpr U seedWidth=6;
#elif defined(WIDE26)
    constexpr U seedWidth=sizeof(uint2);
#else
    constexpr U seedWidth=sizeof(U);
#endif
    L seedBytes=seedWidth*L(stride)*buckets;
#ifdef MIX54
    seedBytes+=4ull*mixed54::wide*buckets;
#endif
    if(input<out+seedBytes && out<input+sizeof(U)*c32seed::domain_words)
        throw std::runtime_error("seed V bitmap overlaps U2 destination");
#ifdef SEED_PRIVATE
    if(stride>=c32seed::reserved){
        c32seed::init_private<<<32,256>>>(sizes);
        CK(cudaGetLastError());
        c32seed::private_scatter<<<c32seed::workers,SEED_THREADS>>>(v,b,sizes,stride,error,k,second,boundary);
        CK(cudaGetLastError());
        U status;
        CK(cudaMemcpy(&status,error,sizeof(U),cudaMemcpyDeviceToHost));
#ifdef SEED_REPORT
        fprintf(stderr,"private quota %u retry %u\n",c32seed::quota,unsigned(bool(status&2u)));
#endif
        if(!(status&2u))return;
        // The caller initializes error to zero. Remove only our retry flag.
        status&=~2u;
        CK(cudaMemcpy(error,&status,sizeof(U),cudaMemcpyHostToDevice));
    }
#endif
#ifdef EVEN53
    CK(cudaMemset(sizes,0,2*buckets*sizeof(U)));
#elif defined(SHARDS53)
    CK(cudaMemset(sizes,0,(1+SHARDS53)*buckets*sizeof(U)));
#else
    CK(cudaMemset(sizes,0,buckets*sizeof(U)));
#endif
    for(U base=0;base<c32seed::domain_words;base+=c32seed::step){
#ifdef PACK27
        // Same stream as scatter. sizes has eight planes of 8192 entries.
        if(base && base%(1u<<24)==0){
            CK(cudaMemcpyAsync(sizes+(base>>24)*buckets,sizes,buckets*sizeof(U),cudaMemcpyDeviceToDevice));
        }
#endif
        c32seed::scatter<<<c32seed::step/SEED_THREADS,SEED_THREADS>>>(v,b,sizes,stride,error,k,base,second,boundary);
    }
#ifdef EVEN53
    CK(cudaGetLastError());
    c32seed::close53<<<buckets,128>>>(sizes,b,stride,error);
#elif defined(SHARDS53)
    CK(cudaGetLastError());
    c32seed::finish53<<<buckets/256,256>>>(sizes,stride,error);
#endif
    CK(cudaGetLastError());
}
