#pragma once
// Both cards still contribute every distinct local endpoint. Only a positive
// observation from this private atomic OR is conclusive before the peer union.
#if !defined(CP104) || !defined(PULL31) || !defined(OVER50) || !defined(INLINE_OWNER) || !defined(RESERVE_OWNER) || !defined(MARK37) || !defined(UONLY58) || !defined(POP67) || !defined(COOP58) || !defined(GATHER67) || defined(PARITY55) || defined(STRIPE37) || defined(TAG63) || defined(SPLIT70) || defined(SIX71) || defined(ENDS61) || defined(GRID55) || defined(PREFETCH_PACKETS) || defined(REPEAT55) || defined(TRACE69) || defined(ORDER69) || defined(FUSE56) || FUSE_SLABS
#error "Use the frozen fringe104 build options"
#endif
static_assert(CP159==1 || CP159==2);
static_assert(routeBins==256 && cells==65536 && MAX_CAP==4480 && packetBytes==41);
static_assert(epochs57==8 && VISIT_THREADS==256 && PIPE_PARTS==16);
constexpr U protected159=epochs57*cells*sizeof(U);
static_assert(protected159==(2u<<20) && L(cells)*MAX_CAP==(280ull<<20));
static_assert(protected159%VISIT_THREADS==0 && MAX_CAP%32==0);

// Launches follow each original 16-bin group. The 2 MiB of cooperative
// epoch cuts remain untouched for finish57. Only the U pass instantiates
// this kernel. V always uses the original CP104 visitor.
template<bool lookup>
__global__ void visit159(U start,U shift,const U* counts,Buffers b,U cap,U* map,U* fail){
    U bin=start+blockIdx.z,cell=blockIdx.y*routeBins+bin;
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=min(cap,counts[cell]))return;
    U idx=cell*cap+q;
    uint4 a=b.e0[idx];uint2 c=b.e1[idx];
    U low[8]={a.x,(a.x>>24)|(a.y<<8),(a.y>>16)|(a.z<<16),a.z>>8,
              a.w,(a.w>>24)|(c.x<<8),(c.x>>16)|(c.y<<16),c.y>>8};
    U m=0;
    if constexpr(!lookup){
        #pragma unroll
        for(U j=0;j<8;j++){
            U x=(bin<<shift)|(low[j]&0xffffffu);
            if(!j || (low[j]&0xffffffu)!=(a.x&0xffffffu)){
                U old=atomicOr(map+(x>>5),1u<<((x&31u)^1u));
                m|=((old>>(x&31u))&1u)<<j;
            }
        }
        if(idx>=protected159)b.owner[idx]=static_cast<unsigned char>(m);
    }else{
        // CP159=2 is a cost control: identical marking, full lookup.
        U known=0;
        if constexpr(CP159==1){
            if(idx>=protected159)known=b.owner[idx];
        }
        m=known;
        #pragma unroll
        for(U j=0;j<8;j++){
            U x=(bin<<shift)|(low[j]&0xffffffu);
            if(!(known&(1u<<j)))
                m|=((map[x>>5]>>(x&31u))&1u)<<j;
#ifdef AUDIT_MAPS
            else if(!(map[x>>5]&(1u<<(x&31u))))
                atomicOr(fail,8u);
#endif
        }
        b.flags[idx]=static_cast<unsigned char>(m);
    }
}
