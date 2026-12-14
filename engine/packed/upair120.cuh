// Included inside tiled::tape109. Preserve the eight-entry packet layout.
// Pair emissions, not input queues: each bin lane carries one packed record.
namespace upair120 {
static_assert(bins==256 && span==(1u<<23) && cap%2==0);
using Buffers=suffix41::Buffers;
struct Packet { uint4 ids,ep; uint2 rest; };

template<bool tail>
__device__ __forceinline__ Packet pack(const U x[][bins],const unsigned char y[][bins],
                                      U h,U n,U owner){
    U ep[8],idx[8];
    #pragma unroll
    for(U j=0;j<8;j++){
        U row=h+(tail && j>=n ? 0u : j);
        U a=x[row][threadIdx.x];
        ep[j]=a&0xffffffu;
        idx[j]=(a>>24)|(U(y[row][threadIdx.x])<<8);
    }
    Packet v;
    v.ids=make_uint4(idx[0]|(idx[1]<<15)|(owner<<30),
                     idx[2]|(idx[3]<<15)|((owner>>2)<<30),
                     idx[4]|(idx[5]<<15)|((owner>>4)<<30),
                     idx[6]|(idx[7]<<15)|((owner>>6)<<30));
    v.ep=make_uint4(ep[0]|(ep[1]<<24),(ep[1]>>8)|(ep[2]<<16),
                    (ep[2]>>16)|(ep[3]<<8),ep[4]|(ep[5]<<24));
    v.rest=make_uint2((ep[5]>>8)|(ep[6]<<16),(ep[6]>>16)|(ep[7]<<8));
    return v;
}

__device__ __forceinline__ void one(Buffers b,U at,Packet a){
    b.ids[at]=a.ids;
    b.e0[at]=a.ep;
    b.e1[at]=a.rest;
}

__device__ __forceinline__ void two(Buffers b,U cell,U* counts,U* fail,Packet a,Packet c){
    U off=atomicAdd(counts+cell,2u),at=cell*cap+off;
    if(off>=cap-1){
        // On a rejected graph the bounded marker may still visit cap-1.
        if(off==cap-1)one(b,at,a);
        atomicOr(fail,1u);
        return;
    }
    b.ids[at]=a.ids;
    b.ids[at+1]=c.ids;
    b.e0[at]=a.ep;
    b.e0[at+1]=c.ep;
    // Singletons or another owner's last drain can shift the pair by one.
    if((at&1u)==0)
        reinterpret_cast<uint4*>(b.e1)[at/2]=make_uint4(a.rest.x,a.rest.y,c.rest.x,c.rest.y);
    else {
        b.e1[at]=a.rest;
        b.e1[at+1]=c.rest;
    }
}

__global__ void route(Key key,U localFirst,U globalFirst,U* counts,Buffers b,U* fail){
    __shared__ U x[16][bins],state[bins];
    __shared__ unsigned char y[16][bins];
    U t=threadIdx.x,owner=blockIdx.x,slab=localFirst+blockIdx.y;
    U base=((globalFirst+slab)<<23)|(owner<<15),cell=slab*bins+t;
    Packet pending{};
    bool full=false;
    state[t]=0;
    __syncthreads();
    // Match CP118 U's four endpoints per thread per tile. At most 1024
    // arrivals per bin can occur before a drain, preserving the page bit.
    #pragma unroll 1
    for(U step=0;step<32768;step+=1024){
        #pragma unroll
        for(U j=0;j<4;j++){
            U off=step+256*j+t;
            U ep=hash_ep<0>(key,base|off,~0u),bin=ep>>24;
            U slot=atomicAdd(state+bin,1u);
            if((slot<<1)<32u){
                U row=(slot&15u)^((slot>>28)&8u);
                x[row][bin]=(ep&0xffffffu)|(off<<24);
                y[row][bin]=static_cast<unsigned char>(off>>8);
            }else{
                U dst=slab*bins+bin,q=atomicAdd(counts+dst,1u);
                U v=ep&0xffffffu;
                if(q<cap)suffix41::put(b,dst,cap,q,owner,v,v,v,v,v,v,v,v,
                                        off,off,off,off,off,off,off,off);
                else atomicOr(fail,1u);
            }
        }
        __syncthreads();
        U s=state[t],n=min(16u,s&0x7fffffffu),h=(s>>28)&8u;
        if(n>=8){
            Packet a=pack<false>(x,y,h,n,owner);
            if(full)two(b,cell,counts,fail,pending,a);
            else pending=a;
            full=!full;
            state[t]=(n-8)|((h^8u)<<28);
        }
        __syncthreads();
    }
    U s=state[t],n=s&0x7fffffffu,h=(s>>28)&8u;
    if(n){
        Packet a=pack<true>(x,y,h,n,owner);
        if(full){
            two(b,cell,counts,fail,pending,a);
            return;
        }
        pending=a;
        full=true;
    }
    if(full){
        U q=atomicAdd(counts+cell,1u);
        if(q<cap)one(b,cell*cap+q,pending);
        else atomicOr(fail,1u);
    }
}
}
