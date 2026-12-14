#pragma once
#if !defined(EPOCH57) || defined(GLOBAL57)
#error "COOP58 requires shared epoch output"
#endif
#ifdef UONLY58
// Keep the V pass on the ordinary large routing grid.
__global__ void normal58(Key key,U first,U shift,U span,U base,const U* live,U* counts,Buffers b,U* fail){
    route<1>(key,first,~0u,shift,span,base,live,counts,b,MAX_CAP,fail,nullptr,0);
}
#endif
// All CTAs must participate, including the inactive tail in the final batch.
template<int side>
__global__
#ifdef RES59
__launch_bounds__(routeBins,RES59)
#endif
void sweep58(Key key,U shift,U span,U ownerBase,const U* live,U* counts,
                        Buffers b,U *fail){
    auto all=cooperative_groups::this_grid();
    U *cuts=reinterpret_cast<U*>(b.owner);
    U *routeCounts=counts;
#ifdef HALF61
    U *upper=cuts+epochs57*cells;
    static_assert((epochs57+1)*sizeof(U)<=MAX_CAP);
    if(blockIdx.x&16)routeCounts=upper;
#endif
    for(U first=0;first<256;first+=BATCH57){
        bool active=first+blockIdx.y<256;
        for(U e=0;e<epochs57;e++){
            if(active){
                route<side>(key,first,~0u,shift,span,ownerBase,live,routeCounts,b,MAX_CAP,fail,nullptr,e*EPOCH57);
            }
            all.sync();
            if(active && blockIdx.x==0){
                U cell=(first+blockIdx.y)*routeBins+threadIdx.x;
#ifdef HALF61
                U packed=min(counts[cell],U(MAX_CAP/2))|(min(upper[cell],U(MAX_CAP/2))<<16);
                cuts[e*cells+cell]=packed;
                if(e+1==epochs57)counts[cell]=packed;
#else
                #pragma unroll
                for(U r=0;r<ways70<side>;r++){
                    U idx=cell*ways70<side>+r;
                    cuts[e*cells*ways70<side>+idx]=counts[idx];
                }
#endif
            }
            // The next batch has separate counters. All working blocks
            // already reached the first barrier before reusing shared memory.
            if(e+1<epochs57)all.sync();
        }
    }
}
template<int side>
void launch58(Key k,U shift,U span,U base,const U *live,U* counts,Buffers b,U *fail,cudaStream_t stream){
    int device,ok,sm,blocks;
    CU(cudaGetDevice(&device));
    CU(cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,device));
    CU(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,sweep58<side>,routeBins,routeShared));
    if(!ok || sm*blocks<EPOCH57*BATCH57)throw std::runtime_error("cooperative grid exceeds residency");
    void* args[]={&k,&shift,&span,&base,&live,&counts,&b,&fail};
    CU(cudaLaunchCooperativeKernel((const void*)sweep58<side>,dim3(EPOCH57,BATCH57),dim3(routeBins),args,routeShared,stream));
}
