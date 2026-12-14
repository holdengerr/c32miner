// Keep all V IDs across the mark boundary and reuse the endpoint planes.
// Only the final window requires stored flags. Replay of the first window
// decodes IDs and performs the V membership test immediately before U2.
#if !defined(CP109) || !defined(DENSE43) || !defined(ORDER43) || !defined(ROUTE_V1) || !defined(EXPAND42) || !defined(DELAY42) || !defined(DIRECT45) || VCAP41!=3072 || GROUP_BITS!=13 || defined(SUM75) || defined(FUSE45) || defined(DECODE75) || defined(REPLAY33) || defined(PAIRED) || defined(AUDIT_MAPS) || defined(MIX54)
#error "CP118 requires the CP109 single Ada routed seed layout"
#endif
namespace v118 {
constexpr U slabs=512,span=1u<<23,bins=256,cap=VCAP41,hot=16;
constexpr U retained=CP118, prefix=slabs-retained, cells=slabs*bins;
constexpr L perSlab=L(bins)*cap, all=slabs*perSlab, tail=retained*perSlab;
constexpr L liveBytes=16*all+tail+4*(cells+1);
constexpr U seedWords=1700000000u;
static_assert(retained>=prefix && prefix>0 && prefix%hot==0 && retained%hot==0);
static_assert(cap%256==0 && all<(1ull<<32) && tail%16==0);
static_assert(liveBytes<=4ull*seedWords && seedWords%256==0);
static_assert(4ull*seedWords+24*tail<=Saved41<1>::space42);

// One block per 32 ID packets. Compact surviving natural IDs before
// evaluating U2, retaining DIRECT45's one population atomic per block.
__global__ void replay(Key key,const U* counts,const uint4* ids,const U* map,
                       U* out,U* next,U limit){
    U slab=blockIdx.y,cell=slab*bins+blockIdx.z;
    U start=blockIdx.x*32,stop=counts[cell];
    if(start>=stop)return;  // uniform, after host overflow check
    U t=threadIdx.x,lane=t&31u,j=t&7u,q=start+(t>>3);
    __shared__ U list[256],count;
    if(!t)count=0;
    bool take=false;
    U id=0;
    if(q<stop){
        uint4 x=ids[cell*cap+q];
        U pair=j<4?(j<2?x.x:x.y):(j<6?x.z:x.w);
        U off=(pair>>(15*(j&1u)))&32767u;
        if(!j || off!=(x.x&32767u)){
            U owner=(x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
            id=(slab<<23)|(owner<<15)|off;
            U ep=hash_ep<1>(key,id,~0u);
            take=(map[ep>>5]>>(ep&31u))&1u;
        }
    }
    U bits=__ballot_sync(~0u,take);
    __syncthreads();
    U pos=lane?0:atomicAdd(&count,__popc(bits));
    pos=__shfl_sync(~0u,pos,0);
    if(take)list[pos+__popc(bits&((1u<<lane)-1u))]=id;
    __syncthreads();
    if(!t && count)atomicAdd(next,count);
    if(t<count)send_u2(key,list[t],out,next,limit);
}

inline void run(Key key,uint4* data,const U* live,U* map,U* out,cudaEvent_t* e,
                U* next,U limit){
    U* arena=reinterpret_cast<U*>(data);
    if(out!=arena+seedWords || 4ull*(seedWords+L(limit))>Saved41<1>::space42)exit(3);
    unsigned char* flags=reinterpret_cast<unsigned char*>(data+all);
    U* counts=reinterpret_cast<U*>(flags+tail);
    U* fail=counts+cells;
    uint4* e0=reinterpret_cast<uint4*>(out);
    uint2* e1=reinterpret_cast<uint2*>(e0+tail);
    CU(cudaMemset(map,0,1ull<<29));
    CU(cudaMemset(counts,0,(cells+1)*4));
    for(U first=0;first<slabs;){
        U n=first?retained:prefix;
        U* local=counts+first*bins;
        suffix41::Buffers buf{e0,data+first*perSlab,e1,nullptr,flags};
        for(U j=0;j<n;j+=hot)
            suffix41::route<1><<<dim3(256,hot),256>>>(key,j,~0u,24,span,first*span,
                live+first*(span/32),local,buf,cap,fail);
        CU(cudaGetLastError());
        if(first)CU(cudaEventRecord(e[0]));
        for(U p=0;p<bins;p+=16)
            suffix41::visit<false><<<dim3(cap/256,n,16),256>>>(p,24,local,buf,cap,map);
        CU(cudaGetLastError());
        first+=n;
    }
    U failed=0;
    CU(cudaMemcpy(&failed,fail,4,cudaMemcpyDeviceToHost));
    if(failed){fprintf(stderr,"CP118 V packet capacity exceeded\n");exit(3);}
    CU(cudaEventRecord(e[1]));
    CU(cudaMemset(next,0,(routeGroups+2)*4));
    suffix41::Buffers last{e0,data+prefix*perSlab,e1,nullptr,flags};
    const U* local=counts+prefix*bins;
    for(U p=0;p<bins;p+=16)
        suffix41::visit<true><<<dim3(cap/256,retained,16),256>>>(p,24,local,last,cap,map);
    CU(cudaGetLastError());
    // The endpoint planes alias B. All endpoint accesses have finished on
    // this stream. Only the immutable ID, flag and counter planes remain.
    last.e0=nullptr;
    last.e1=nullptr;
    seed41<false><<<dim3(cap/32,bins,retained),256>>>(key,local,last,cap,
        prefix*span,out,next,limit,map);
    CU(cudaGetLastError());
    replay<<<dim3(cap/32,prefix,bins),256>>>(key,counts,data,map,out,next,limit);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[2]));
}
}
