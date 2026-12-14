namespace early131 {
#if !defined(CP120) || CLEAR78!=3 || defined(PARITY55) || defined(CP125)
#error "CP131 requires CP120 partner-bit marking and reject-only U output"
#endif
constexpr U end=slabs-window,start=end-3*window;
static_assert(window==96 && start==128 && end==416 && start%hot==0 && end%hot==0);
static_assert(bytes+(end-start)*perSlab<=Saved41<1>::space42);
static_assert(CP131==1 || CP131==2);

__global__ void mark(U bin0,const U* counts,suffix41::Buffers b,U* map,
                     unsigned char* known){
    U bin=bin0+blockIdx.z,cell=blockIdx.y*bins+bin;
    U q=blockIdx.x*256+threadIdx.x;
    if(q>=min(cap,counts[cell]))return;
    U idx=cell*cap+q;
    uint4 a=b.e0[idx];uint2 c=b.e1[idx];
    U lows[8]={a.x,(a.x>>24)|(a.y<<8),(a.y>>16)|(a.z<<16),a.z>>8,
               a.w,(a.w>>24)|(c.x<<8),(c.x>>16)|(c.y<<16),c.y>>8};
    U hits=0;
    // Map bit x is set only by x^1. An earlier positive is permanent.
    // Missing observations (including repeated first endpoints) stay unknown.
    #pragma unroll
    for(U j=0;j<8;j++){
        U low=lows[j]&0xffffffu;
        if(!j || low!=(a.x&0xffffffu)){
            U x=(bin<<24)|low;
            U before=atomicOr(map+(x>>5),1u<<((x&31u)^1u));
            hits|=((before>>(x&31u))&1u)<<j;
        }
    }
    known[idx]=static_cast<unsigned char>(hits);
}

__global__ void filter(Key key,const U* counts,const uint4* ids,const U* map,
                       U* out,U first,const unsigned char* known){
    U slab=first+blockIdx.y,cell=slab*bins+blockIdx.z;
    U t=threadIdx.x,slot=t&7u,row=blockIdx.x*32,stop=counts[cell];
    if(row>=stop)return; // uniform block exit after host capacity check
    U q=row+(t>>3),idx=cell*cap+q;
    bool need=q<stop;
    if(need)need=!(known[idx-start*perSlab]&(1u<<slot));
    U id=0;
    if(need){
        uint4 x=ids[idx];
        U pair=slot<4?(slot<2?x.x:x.y):(slot<6?x.z:x.w);
        U off=(pair>>(15*(slot&1u)))&32767u;
        need=!slot || off!=(x.x&32767u);
        U owner=(x.x>>30)|((x.y>>30)<<2)|((x.z>>30)<<4)|((x.w>>30)<<6);
        id=(slab<<23)|(owner<<15)|off;
    }
#if CP131==2
    // Compact unresolved IDs before the six rounds, avoiding sparse warps.
    __shared__ U list[256],total;
    U lane=t&31u,bits=__ballot_sync(~0u,need);
    if(!t)total=0;
    __syncthreads();
    U pos=lane?0:atomicAdd(&total,__popc(bits));
    pos=__shfl_sync(~0u,pos,0);
    if(need)list[pos+__popc(bits&((1u<<lane)-1u))]=id;
    __syncthreads();
    if(t>=total)return;
    id=list[t];
#else
    if(!need)return;
#endif
    U x=hash_ep<0>(key,id,~0u);
    if(!(map[x>>5]&(1u<<(x&31u))))atomicAnd(out+(id>>5),~(1u<<(id&31u)));
}
}
