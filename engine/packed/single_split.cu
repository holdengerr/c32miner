#if defined(SUM75) && (!defined(ROUTE_V1) || !defined(CACHE41) || !defined(DENSE43))
#error "SUM75 requires routed V with dense suffix"
#endif
// CUDA first-pair experiment with 256 per-CTA queues, 16-endpoint packets.
// Build alongside packed.cu with nvcc -O3 -std=c++17 -arch=sm_70 split.cu -o split
#define C32_PACKED_LIBRARY
#include "packed.cu"
#ifdef FAST_ROUTE
#include "fast_ep.cuh"
#endif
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
#ifdef FAST_ROUTE
    return fast_ep<side>(k,i,mask);
#else
    const L m=2ull*i+side;
    k.d^=m;
    #pragma unroll
    for(int j=0;j<6;j++){
        if(j==2){k.a^=m; k.c^=255;}
        round_sip(k.a,k.b,k.c,k.d);
    }
    return U(k.a^k.b^k.c^k.d)&mask;
#endif
}
__device__ __forceinline__ void mark_partner(U *map, U x) {
    atomicOr(map+(x>>5),1u<<((x&31)^1u));
}

#if defined(COMPACT_RANK) && !defined(COMPACT_V)
#error "COMPACT_RANK requires COMPACT_V"
#endif
#ifdef COMPACT_V
// Enable a bit per V pass: 1 presence, 2 ordered IDs, 3 both. Each warp
// owns 32*B consecutive natural IDs. Its lanes densely enumerate set bits
// before the expensive hash. Existing spill paths and packet formats apply.
static_assert(COMPACT_V>=1 && COMPACT_V<=3);
#ifndef COMPACT_RANK
#define COMPACT_RANK 0
#endif
static_assert(COMPACT_RANK>=0 && COMPACT_RANK<=3);
template<unsigned B, unsigned Pass>
__device__ __forceinline__ U pack_v(const U* live,U base,U off,U extent,
                                  unsigned char* ids){
    static_assert(B==1 || B==2 || B==4 || B==8,
                  "V compaction requires a power of two burst <=8");
    U lane=threadIdx.x&31;
    if constexpr((COMPACT_RANK & Pass)!=0){
        // Each lane represents one bit of each warp-uniform live word.
        // Prefix popcounts assign disjoint, ordered byte slots 0..255.
        // Check the relative offset before adding base (the last CTA can
        // extend past UINT_MAX). A full tile count of 256 still fits in U.
        const U earlier=(1u<<lane)-1u;
        U n=0;
        #pragma unroll
        for(unsigned w=0;w<B;++w){
            const U at=off+w*32;
            const U bits=at<extent ? live[(base+at)>>5] : 0u;
            const U rank=n+__popc(bits&earlier);
            if(bits&(1u<<lane)) ids[rank]=static_cast<unsigned char>(w*32+lane);
            n+=__popc(bits);
        }
        __syncwarp();
        return n;
    }
    U j=off+lane*B;
    // Any final partial tile ends on a word boundary. Guard before adding
    // base to avoid addressing the first word past UINT_MAX on the last CTA.
    U bits=j<extent ? (live[(base+j)>>5]>>((lane*B)&31))&((1u<<B)-1) : 0;
    U len=__popc(bits),end=len;
    #pragma unroll
    for(int s=1;s<=16;s*=2){
        U v=__shfl_up_sync(~0u,end,s);
        if(lane>=U(s)) end+=v;
    }
    U at=end-len;
    U n=__shfl_sync(~0u,end,31);
    while(bits){
        ids[at++]=static_cast<unsigned char>(lane*B+__ffs(bits)-1);
        bits&=bits-1;
    }
    __syncwarp();
    return n;
}
#endif

#ifdef PACKET80
#if defined(PLANE45) || defined(HALF46)
#error "PACKET80 requires three vectors per 16-endpoint packet"
#endif
// Group nearby packets into three short vector arrays, one per field.
// Flatten all 256 bins before grouping: cap need not be tile aligned.
// Every tile has exactly 3*N uint4 slots, even at the final bin.
static_assert(PACKET80>=2 && PACKET80<=256 && (PACKET80&(PACKET80-1))==0);
__device__ __forceinline__ U packet80_base(U packet){
    return packet+2u*(packet&~U(PACKET80-1));
}
#endif

// Each source lane emits to a bucket by its high 8 bits. The bucket owner
// alternates between its two 16-entry pages. Any overflow, partial page or
// over-capacity packet is applied to the bitset directly instead of lost.
template<int side>
__global__ void queue_stage(Key key,U base,U chunk,U mask,U shift,const U* live,
                            U* counts,uint4 *data,U cap,U* map) {
    const U t=threadIdx.x;
#ifdef HALF46
    constexpr U packet=8;
#else
    constexpr U packet=16;
#endif
#ifdef QUEUE94
    // The bin already supplies the high byte. Store the remaining 24
    // bits in two planes, keeping the same slots and page barriers.
    __shared__ unsigned short low94[2*packet][256];
    __shared__ unsigned char high94[2*packet][256];
    __shared__ U used[256];
    auto store94=[&](U row,U col,U x){
        low94[row][col]=static_cast<unsigned short>(x);
        high94[row][col]=static_cast<unsigned char>(x>>16);
    };
    auto load94=[&](U row){
        return U(low94[row][t])|(U(high94[row][t])<<16);
    };
#define STORE94(row,col,val) store94(row,col,val)
#define LOAD94(row) load94(row)
#else
    __shared__ U queue[2*packet][256], used[256];
#define STORE94(row,col,val) queue[row][col]=(val)&0xffffffu
#define LOAD94(row) queue[row][t]
#endif
    used[t]=0;
#ifdef RING46
    // Keep the front page in bit 31 across atomic increments. At most
    // 256*BURST appends between drains so no carry into this bit.
    constexpr U pageShift=packet==16?27:28;
#else
    __shared__ U page[256];
    page[t]=0;
#endif
    __syncthreads();
    const U loops=(chunk+gridDim.x*256*BURST-1)/(gridDim.x*256*BURST);
    for(U step=0;step<loops;++step){
#if defined(COMPACT_V) && (COMPACT_V & 1)
        __shared__ unsigned char packed[side?256*BURST:1];
        U w=(t&~31u)*BURST, begin=(step*gridDim.x+blockIdx.x)*256*BURST+w;
        U nlive=0;
        if constexpr(side) nlive=pack_v<BURST,1>(live,base,begin,chunk,packed+w);
#endif
        #pragma unroll
        for(int j=0;j<BURST;j++){
#if defined(COMPACT_V) && (COMPACT_V & 1)
            U i;
            if constexpr(side){
                U ix=j*32+(t&31);
                if(ix>=nlive)continue;
                i=base+begin+packed[w+ix];
            }else{
                U off=(((step*BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
                if(off>=chunk)continue;
                i=base+off;
            }
#else
            U off=(((step*BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=chunk) continue;
            const U i=base+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
#endif
            const U x=hash_ep<side>(key,i,mask), prefix=x>>shift;
#ifdef HOT46
            // Bypass packet storage for a fixed, cache-sized bitmap region.
            static_assert(HOT46<=256 && HOT46>0);
            if(prefix<HOT46){mark_partner(map,x);continue;}
#endif
            U slot=atomicAdd(used+prefix,1u);
#ifdef RING46
            if((slot<<1)<4*packet) STORE94((slot&(2*packet-1))^((slot>>pageShift)&packet),prefix,x);
#else
            if(slot<2*packet) STORE94(slot^page[prefix],prefix,x);
#endif
            else mark_partner(map,x);
        }
        __syncthreads();
#ifdef RING46
        const U state=used[t],n=state&0x7fffffffu,front=(state>>pageShift)&packet;
#else
        const U n=used[t],front=page[t];
#endif
        if(n>=packet){
            U q=atomicAdd(counts+t,1u);
            if(q<cap){
                uint4 a,b,c;
                #pragma unroll
                for(int j=0;j<packet/4;j++){
                    U w=LOAD94(front+j*4),x=LOAD94(front+j*4+1);
                    U y=LOAD94(front+j*4+2),z=LOAD94(front+j*4+3);
                    U l=w|(x<<24),m=(x>>8)|(y<<16),r=(y>>16)|(z<<8);
                    if(j==0){a.x=l;a.y=m;a.z=r;}
                    if(j==1){a.w=l;b.x=m;b.y=r;}
                    if(j==2){b.z=l;b.w=m;c.x=r;}
                    if(j==3){c.y=l;c.z=m;c.w=r;}
                }
#ifdef HALF46
                U addr=t*cap+q;
                data[addr]=a;
                reinterpret_cast<uint2*>(data+256*cap)[addr]=make_uint2(b.x,b.y);
#elif defined(PLANE45)
                const U plane=256*cap;
                U addr=t*cap+q;
                data[addr]=a;data[addr+plane]=b;data[addr+2*plane]=c;
#elif defined(PACKET80)
                const U addr=packet80_base(t*cap+q);
                data[addr]=a;data[addr+PACKET80]=b;data[addr+2*PACKET80]=c;
#else
                U addr=(t*cap+q)*3;
                data[addr]=a; data[addr+1]=b; data[addr+2]=c;
#endif
            }else{
                for(U j=0;j<packet;++j) mark_partner(map,(t<<shift)|LOAD94(front+j));
            }
#ifdef RING46
            used[t]=(min(n,2*packet)-packet)|((front^packet)<<pageShift);
#else
            used[t]=min(n,2*packet)-packet; page[t]=front^packet;
#endif
        }
        __syncthreads();
    }
    // Drain even a completely full second page.
#ifdef RING46
    U last=used[t];
    for(U j=0;j<(last&0x7fffffffu);++j) mark_partner(map,(t<<shift)|LOAD94(((last>>pageShift)&packet)+j));
#else
    for(U j=0;j<used[t];++j) mark_partner(map,(t<<shift)|LOAD94(page[t]+j));
#endif
#undef STORE94
#undef LOAD94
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
#ifdef HALF46
    const U addr=t*cap+j;
    const uint4 a=data[addr];
    const uint2 b=reinterpret_cast<const uint2*>(data+256*cap)[addr];
    consume4(map,top,a.x,a.y,a.z); consume4(map,top,a.w,b.x,b.y);
#else
#ifdef PLANE45
    const U addr=t*cap+j,plane=256*cap;
    const uint4 a=data[addr], b=data[addr+plane], c=data[addr+2*plane];
#elif defined(PACKET80)
    const U addr=packet80_base(t*cap+j);
    const uint4 a=data[addr], b=data[addr+PACKET80], c=data[addr+2*PACKET80];
#else
    const U addr=(t*cap+j)*3;
    const uint4 a=data[addr], b=data[addr+1], c=data[addr+2];
#endif
    consume4(map,top,a.x,a.y,a.z); consume4(map,top,a.w,b.x,b.y);
    consume4(map,top,b.z,b.w,c.x); consume4(map,top,c.y,c.z,c.w);
#endif
}

#ifndef ORDER_BURST
#define ORDER_BURST 3
#endif
#ifndef ORDER_CTA
#define ORDER_CTA 20
#endif
#ifndef ORDER_SLABS
#define ORDER_SLABS 1
#endif
static_assert((ORDER_SLABS&(ORDER_SLABS-1))==0 && ORDER_SLABS<=16 && ORDER_SLABS>0);
#ifdef ROUTE_V1
// Match the chain partition width and 32-ID interleave.
#ifndef GROUP_BITS
#define GROUP_BITS 14
#endif
constexpr U routeGroups=1u<<GROUP_BITS;
#ifdef SUM75
// The same stream has finished routing. Every accepted V edge incremented
// exactly one bucket, including any edge that triggered the overflow flag.
__global__ void sum75(U* next){
    U sum=0;
    for(U i=threadIdx.x;i<routeGroups;i+=blockDim.x)sum+=next[2+i];
    for(int d=16;d;d>>=1)sum+=__shfl_down_sync(~0u,sum,d);
    if(!(threadIdx.x&31))atomicAdd(next,sum);
}
#endif
__device__ __forceinline__ void send_u2(Key key,U i,U *out,U *next,U limit){
    U p=hash_ep<0>(key,i,~0u)>>(32-GROUP_BITS);
    U s=atomicAdd(next+2+p,1u);
    if(s<((limit>>GROUP_BITS)&~31u))out[((s>>5)*routeGroups+p)*32+(s&31)]=i;
    else atomicExch(next+1,1u);
}
#endif
#ifdef CLEAR78
#if !defined(CACHE41) || !(CACHE41&1) || !defined(HOT_SLABS) || !defined(ROUTE_V1) || (defined(AGAIN45) && CLEAR78!=3) || defined(FLAT76) || defined(MASK78) || defined(REPLAY78) || CLEAR78<1 || CLEAR78>3
#error "CLEAR78 needs the single-card U suffix layout"
#endif
#endif
__device__ __forceinline__ void admit(Key key,U x,U i,const U *map,U *out,U* next,U limit) {
#if CLEAR78 & 1
    if(!next){
        if(!((map[x>>5]>>(x&31))&1u))atomicAnd(out+(i>>5),~(1u<<(i&31)));
        return;
    }
#endif
    if((map[x>>5]>>(x&31))&1u){
        if(next){
#ifdef ROUTE_V1
#ifndef SUM75
            atomicAdd(next,1u);
#endif
            send_u2(key,i,out,next,limit);
#else
            U pos=atomicAdd(next,1u); if(pos<limit)out[pos]=i;
#endif
        }
        else atomicOr(out+(i>>5),1u<<(i&31));
    }
}

#ifdef SAVE40
#if !defined(ROUTE_V1) || !defined(HOT_SLABS) || !defined(ID_ONLY) || defined(SCATTER_IDS)
#error "SAVE40 needs direct split with ID-only hot output"
#endif
#endif
// Bucket by (ID slab, endpoint prefix). 16 active slabs per routing pass.
// Hot target working set per tile is 2 MiB of presence bits and 2 MiB of
// output bits. The endpoint prepass allocation can be recycled here.
#ifdef HALF76
#if ORDER_CTA!=33 || ORDER_BURST!=4 || !defined(ID_ONLY) || !defined(HOT_SLABS) || !defined(CACHE41) || defined(SAVE40) || defined(SCATTER_IDS) || defined(AGAIN45) || defined(FLAT76)
#error "HALF76 expects the compact45 split grid"
#endif
// Rows within one U queue are separated by 33. The anchor can wrap on
// the last partial step, so subtract and invert in Z/(2^16).
static_assert((33761u*33u&65535u)==1);
__device__ __forceinline__ U delta76(U anchor,U id){
    return ((anchor-(id>>8))*33761u)&65535u;
}
__device__ __forceinline__ U read76(uint4 v,U j,U high){
    U anchor=(v.x>>28)|((v.y>>28)<<4)|((v.z>>28)<<8)|((v.w>>28)<<12);
    U pair=j<4?(j<2?v.x:v.y):(j<6?v.z:v.w);
    U field=(pair>>(14*(j&1)))&16383;
#ifdef LOW76
    // The low six row bits identify one of the latest 64 rows of this
    // producer since 33 is its own inverse modulo 64.
    U age=((anchor-(field>>8))*33u)&63u;
    return high|(((anchor-33*age)&65535)<<8)|(field&255);
#else
    return high|(((anchor-33*(field>>8))&65535)<<8)|(field&255);
#endif
}
#endif
#ifdef KEEP77
#if !defined(LOW76) || !defined(HALF76) || !defined(EXPAND42) || (KEEP77!=16 && KEEP77!=24 && KEEP77!=32)
#error "KEEP77 requires compact45 with LOW76, HALF76 and endpoint plane bytes 16,24,32"
#endif
__device__ __forceinline__ uint3 pack77(U a,U b,U c,U d){
    return make_uint3((a&0xffffffu)|(b<<24),((b&0xffffffu)>>8)|(c<<16),
                      ((c&0xffffffu)>>16)|(d<<8));
}
#endif
#ifdef PACK97
#if !defined(ID_ONLY) || !defined(ROUTE_V1) || !defined(DIRECT45) || !defined(CACHE41) || !defined(HOT_SLABS) || defined(AGAIN45) || defined(FLAT76) || defined(SCATTER_IDS) || defined(HALF76) || defined(SAVE40) || defined(KEEP77)
#error "PACK97 requires the ordinary C32 direct V prefix"
#endif
// Each source slab spans 2^24 consecutive IDs and each bin spans 2^24
// endpoint values. The first plane stores eight (ID24, endpoint8) words.
// The second plane stores the remaining 16 endpoint bits per entry.
__device__ __forceinline__ U unpack97(U word,U high,U bin){
    return (bin<<24)|((high&65535u)<<8)|(word>>24);
}
#endif
template<int side> __global__ void route(Key key,U base,U mask,U shift,U span,
                  const U *live,U *counts,uint4 *data,U cap,const U *map,U *out,U* next,U limit) {
#ifdef PACK97
    __shared__ unsigned short high97[side?16:1][256];
#endif
#ifdef KEEP77
    __shared__ U ep77[side?1:16][256];
#endif
#if !defined(ID_ONLY) || defined(SAVE40)
#ifdef SAVE40
    static_assert(SAVE40>=1 && SAVE40<=3);
    constexpr bool keep40=SAVE40&(1<<side);
    __shared__ U xx[keep40?16:1][256];
#else
    __shared__ U xx[16][256];
#endif
#endif
#ifdef ROW77
    static_assert(KEEP77==24 || KEEP77==16);
    using Slot77=typename std::conditional<side!=0,U,unsigned short>::type;
    __shared__ Slot77 ii[16][256];
#else
    __shared__ U ii[16][256];
#endif
    __shared__ U used[256],page[256];
    U t=threadIdx.x, slab=blockIdx.y;
    used[t]=0; page[t]=0;
    __syncthreads();
    U loops=(span+gridDim.x*256*ORDER_BURST-1)/(gridDim.x*256*ORDER_BURST);
    for(U step=0;step<loops;step++){
#if defined(COMPACT_V) && (COMPACT_V & 2)
        __shared__ unsigned char packed[side?256*ORDER_BURST:1];
        U w=(t&~31u)*ORDER_BURST, begin=(step*gridDim.x+blockIdx.x)*256*ORDER_BURST+w;
        U nlive=0;
        if constexpr(side) nlive=pack_v<ORDER_BURST,2>(live,base+slab*span,begin,span,packed+w);
#endif
        #pragma unroll
        for(int j=0;j<ORDER_BURST;j++){
#if defined(COMPACT_V) && (COMPACT_V & 2)
            U i;
            if constexpr(side){
                U ix=j*32+(t&31);
                if(ix>=nlive)continue;
                i=base+slab*span+begin+packed[w+ix];
            }else{
                U off=(((step*ORDER_BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
                if(off>=span)continue;
                i=base+slab*span+off;
            }
#else
            U off=(((step*ORDER_BURST+j)*gridDim.x+blockIdx.x)<<8)+t;
            if(off>=span) continue;
            U i=base+slab*span+off;
            if constexpr(side) if(!(live[i>>5]&(1u<<(i&31)))) continue;
#endif
            U x=hash_ep<side>(key,i,mask),p=x>>shift;
            U slot=atomicAdd(used+p,1u);
            if(slot<16){
                U s=slot^page[p];
#ifdef PACK97
                if constexpr(side){
                    ii[s][p]=(i&0xffffffu)|(x<<24);
                    high97[s][p]=static_cast<unsigned short>(x>>8);
                }else ii[s][p]=i;
#elif defined(ROW77)
                if constexpr(!side){
                    ii[s][p]=i>>8;
                    ep77[s][p]=(x&0xffffff)|(i<<24);
                }else ii[s][p]=i;
#else
                ii[s][p]=i;
#ifdef KEEP77
                if constexpr(!side)ep77[s][p]=x;
#endif
#endif
#if !defined(ID_ONLY) || defined(SAVE40)
#ifdef SAVE40
                if constexpr(keep40)
#endif
                xx[s][p]=x;
#endif
            }else admit(key,x,i,map,out,next,limit);
        }
        __syncthreads();
        U n=used[t],h=page[t];
        if(n>=8){
            U cell=slab*256+t;
#ifdef HALF76
            if constexpr(!side){
                U anchor=(4*step+3)*33+blockIdx.x;
                U words[4],any=0;
                #pragma unroll
                for(U k=0;k<4;k++){
                    U a=ii[h+2*k][t],b=ii[h+2*k+1][t];
#ifdef ROW77
                    a=(a<<8)|(ep77[h+2*k][t]>>24);
                    b=(b<<8)|(ep77[h+2*k+1][t]>>24);
#endif
#ifdef LOW76
                    // Compare unwrapped row distances even on the last
                    // partial burst. Very old queued IDs must spill.
                    any=max(any,anchor-min((a>>8)&65535u,(b>>8)&65535u));
                    words[k]=(a&16383)|((b&16383)<<14)|((anchor>>(4*k))<<28);
#else
                    U da=delta76(anchor,a), db=delta76(anchor,b);
                    any|=da|db;
                    words[k]=(a&255)|(da<<8)|((b&255)<<14)|(db<<22)|((anchor>>(4*k))<<28);
#endif
                }
#ifdef LOW76
                U q=any<64*33?atomicAdd(counts+cell,1u):cap;
#else
                U q=any<64?atomicAdd(counts+cell,1u):cap;
#endif
                if(q<cap){
                    U pos=cell*cap+q;
                    data[pos]=make_uint4(words[0],words[1],words[2],words[3]);
#ifdef KEEP77
                    U stride=4096u*cap;
#if KEEP77==16
                    uint3 a=pack77(ep77[h][t],ep77[h+1][t],ep77[h+2][t],ep77[h+3][t]);
                    data[stride+pos]=make_uint4(a.x,a.y,a.z,ep77[h+4][t]&0xffffffu);
#elif KEEP77==24
                    uint3 a=pack77(ep77[h][t],ep77[h+1][t],ep77[h+2][t],ep77[h+3][t]);
                    uint3 b=pack77(ep77[h+4][t],ep77[h+5][t],ep77[h+6][t],ep77[h+7][t]);
                    data[stride+pos]=make_uint4(a.x,a.y,a.z,b.x);
                    reinterpret_cast<uint2*>(data+2*stride)[pos]=make_uint2(b.y,b.z);
#else
                    #pragma unroll
                    for(U k=0;k<2;k++){
                        U a=h+4*k;
                        data[(1+k)*stride+pos]=make_uint4(ep77[a][t],ep77[a+1][t],ep77[a+2][t],ep77[a+3][t]);
                    }
#endif
#endif
                }
                else for(U j=0;j<8;j++){
                    U i=ii[h+j][t];
#ifdef ROW77
                    i=base+(slab<<24)+(i<<8)+(ep77[h+j][t]>>24);
#endif
                    admit(key,hash_ep<0>(key,i,mask),i,map,out,next,limit);
                }
            }else{
#endif
            U q=atomicAdd(counts+cell,1u);
            if(q<cap){
#ifdef ID_ONLY
                #pragma unroll
                for(U j=0;j<2;++j){
                    U a=h+j*4; data[(cell*cap+q)*2+j]=make_uint4(ii[a][t],ii[a+1][t],ii[a+2][t],ii[a+3][t]);
#ifdef SAVE40
                    if constexpr(keep40)
                        data[((4096u+cell)*cap+q)*2+j]=make_uint4(xx[a][t],xx[a+1][t],xx[a+2][t],xx[a+3][t]);
#endif
                }
#ifdef PACK97
                if constexpr(side){
                    U pair[4];
                    #pragma unroll
                    for(U j=0;j<4;j++)
                        pair[j]=U(high97[h+2*j][t])|(U(high97[h+2*j+1][t])<<16);
                    data[2*4096u*cap+cell*cap+q]=make_uint4(pair[0],pair[1],pair[2],pair[3]);
                }
#endif
            }else for(U j=0;j<8;++j){
#ifdef PACK97
                if constexpr(side){
                    U word=ii[h+j][t],i=base+(slab<<24)+(word&0xffffffu);
                    admit(key,unpack97(word,high97[h+j][t],t),i,map,out,next,limit);
                }else
#endif
                {
                U i=ii[h+j][t]; admit(key,hash_ep<side>(key,i,mask),i,map,out,next,limit);
                }
            }
#else
                #pragma unroll
                for(U j=0;j<4;++j){
                    U a=h+j*2; data[(cell*cap+q)*4+j]=make_uint4(xx[a][t],ii[a][t],xx[a+1][t],ii[a+1][t]);
                }
            }else for(U j=0;j<8;++j) admit(key,xx[h+j][t],ii[h+j][t],map,out,next,limit);
#endif
#ifdef HALF76
            }
#endif
            used[t]=min(n,16u)-8; page[t]=h^8;
        }
        __syncthreads();
    }
    for(U j=0;j<used[t];j++){
        U i=ii[page[t]+j][t];
#ifdef PACK97
        if constexpr(side){
            U x=unpack97(i,high97[page[t]+j][t],t);
            admit(key,x,base+(slab<<24)+(i&0xffffffu),map,out,next,limit);
            continue;
        }
#endif
#ifdef ROW77
        if constexpr(!side)i=base+(slab<<24)+(i<<8)+(ep77[page[t]+j][t]>>24);
#endif
#ifdef ID_ONLY
        admit(key,hash_ep<side>(key,i,mask),i,map,out,next,limit);
#else
        admit(key,xx[page[t]+j][t],i,map,out,next,limit);
#endif
    }
}

// Evaluate matches in endpoint order, retaining a single validated bit
// per record. Then visit the same records in ID order for output updates.
// The shape of the two steps keeps one target bitmap hot at a time.
template<int side> __global__ void lookup_mask(Key key,U mask,const U *counts,
            const uint2 *data,U cap,const U *map,unsigned char *flags){
    U cell=blockIdx.y*256+blockIdx.z;
    U off=blockIdx.x*blockDim.x+threadIdx.x;
    U index=cell*cap*8+off;
    bool pass=false;
    if(off<8*min(cap,counts[cell])){
#ifdef ID_ONLY
        U i=reinterpret_cast<const U*>(data)[index];
        U x=hash_ep<side>(key,i,mask);
#else
        U x=data[index].x;
#endif
        pass=(map[x>>5]>>(x&31))&1u;
    }
    U bits=__ballot_sync(0xffffffffu,pass);
    // cap is rounded to a multiple of four, giving 32 aligned records.
    if(!(threadIdx.x&31) && off<8*cap) reinterpret_cast<U*>(flags)[index>>5]=bits;
}
#ifdef SCATTER_IDS
#ifndef HOT_SLABS
#error "SCATTER_IDS requires HOT_SLABS"
#endif
#ifndef CELL_STRIPE
#define CELL_STRIPE 32
#endif
static_assert(CELL_STRIPE==16 || CELL_STRIPE==32);
__device__ __forceinline__ U cell_offset(U cell,U off){
#ifdef CELL_MAJOR
    return cell*69664+off;
#else
    return ((off/CELL_STRIPE)*4096+cell)*CELL_STRIPE+off%CELL_STRIPE;
#endif
}
template<int side> __global__ void scatter_ids(Key key,U base,U mask,U shift,U span,
                 const U *live,U *counts,U *ids,U cap,const U *map,U *out,U* next,U limit){
#ifdef SCATTER_MIX
    U j=(blockIdx.x&15)*span+(blockIdx.x>>4)*blockDim.x+threadIdx.x;
#else
    U j=blockIdx.x*blockDim.x+threadIdx.x;
#endif
    if(j>=16*span)return;
    U i=base+j;
    if constexpr(side) if(!(live[i>>5]&(1u<<(i&31))))return;
    U x=hash_ep<side>(key,i,mask);
    U cell=(j>>shift)*256+(x>>shift);
    U off=atomicAdd(counts+cell,1u);
    if(off<8*cap)ids[cell_offset(cell,off)]=i;
    else admit(key,x,i,map,out,next,limit);
}
#endif
#ifdef HOT_SLABS
static_assert(HOT_SLABS>0 && 16%HOT_SLABS==0);
#ifndef ID_ONLY
#error "HOT_SLABS requires ID_ONLY"
#endif
// Hold HOT_SLABS output slabs in L2 through all 256 endpoint prefixes.
template<typename T> __device__ __forceinline__ T packet77(const T* p){
#ifdef STREAM77
    return __ldcs(p);
#else
    return *p;
#endif
}
template<int side> __global__ void hot_output(Key key,U mask,const U *counts,
                    const U *ids,U cap,const U *map,U *out,U base){
#ifdef TILE78
    // Each group of HOT_SLABS visits TILE78 prefixes at a time. Keep
    // SUB78 consecutive output slabs active inside each such tile.
    static_assert(TILE78>0 && 256%TILE78==0 && SUB78>0 && HOT_SLABS%SUB78==0);
    U y=blockIdx.y;
    U slab=blockIdx.z*HOT_SLABS+(y/(TILE78*SUB78))%(HOT_SLABS/SUB78)*SUB78+y%SUB78;
    U p=y/(TILE78*HOT_SLABS)*TILE78+(y/SUB78)%TILE78;
    U cell=slab*256+p;
#else
    U slab=blockIdx.z*HOT_SLABS+blockIdx.y%HOT_SLABS;
    U cell=slab*256+blockIdx.y/HOT_SLABS;
#endif
    U off=blockIdx.x*blockDim.x+threadIdx.x;
#if KEEP77==16
    // Every warp handles a single packet position. Only three of the
    // eight warps execute the hash, with all their valid lanes active.
    off=blockIdx.x*256+(threadIdx.x&31)*8+(threadIdx.x>>5);
#endif
#ifdef SCATTER_IDS
    if(off>=min(8*cap,counts[cell]))return;
    U i=ids[cell_offset(cell,off)];
#else
    if(off>=8*min(cap,counts[cell])) return;
#ifdef HALF76
    U i=read76(packet77(reinterpret_cast<const uint4*>(ids)+cell*cap+(off>>3)),off&7,base+(slab<<24));
#else
    U i=packet77(ids+cell*cap*8+off);
#endif
#endif
#ifdef KEEP77
    U stride=4096u*cap,pos=cell*cap+(off>>3),j=off&7;
    const uint4* data=reinterpret_cast<const uint4*>(ids);
#if KEEP77==16
    U x;
    if(j<5){
        uint4 a=packet77(data+stride+pos);
        U frag=j==0?a.x:j==1?(a.x>>24)|(a.y<<8):j==2?(a.y>>16)|(a.z<<16):j==3?a.z>>8:a.w;
        x=((cell&255u)<<24)|(frag&0xffffffu);
    }else x=hash_ep<side>(key,i,mask);
#elif KEEP77==24
    uint4 a=packet77(data+stride+pos);
    uint2 b=packet77(reinterpret_cast<const uint2*>(data+2*stride)+pos);
    U l=j<4?a.x:a.w,m=j<4?a.y:b.x,r=j<4?a.z:b.y;
    U frag=(j&3)==0?l:(j&3)==1?(l>>24)|(m<<8):(j&3)==2?(m>>16)|(r<<16):r>>8;
    U x=((cell&255u)<<24)|(frag&0xffffffu);
#else
    U x=ids[4*((1+(j>>2))*stride+pos)+(j&3)];
#endif
#elif defined(SAVE40) && (SAVE40 & 1)
    U x=ids[(4096u+cell)*cap*8+off];
#else
    U x=hash_ep<side>(key,i,mask);
#endif
#ifdef LOAD78
#if LOAD78==1
    U word=__ldcg(map+(x>>5));
#elif LOAD78==2
    U word=__ldcs(map+(x>>5));
#elif LOAD78==3
    U word=__ldg(map+(x>>5));
#endif
#else
    U word=map[x>>5];
#endif
#if CLEAR78 & 1
    if(!((word>>(x&31))&1u))atomicAnd(out+(i>>5),~(1u<<(i&31)));
#else
    if((word>>(x&31))&1u)atomicOr(out+(i>>5),1u<<(i&31));
#endif
}
#endif
__global__ void write_mask(const U *counts,const uint2 *data,U cap,const unsigned char *flags,U *out){
    U slab=blockIdx.z*ORDER_SLABS+(blockIdx.y%ORDER_SLABS);
    U cell=slab*256+blockIdx.y/ORDER_SLABS;
    U off=blockIdx.x*blockDim.x+threadIdx.x;
    if(off>=8*min(cap,counts[cell])) return;
    U index=cell*cap*8+off;
#ifdef ID_ONLY
    U i=reinterpret_cast<const U*>(data)[index];
#else
    U i=data[index].y;
#endif
    if((reinterpret_cast<const U*>(flags)[index>>5]>>(index&31))&1u)
        atomicOr(out+(i>>5),1u<<(i&31));
}
#ifndef STAGE_PASSES
#define STAGE_PASSES 1
#endif
static_assert(STAGE_PASSES==1 || STAGE_PASSES==2 || STAGE_PASSES==4);
__global__ void direct_ids(Key key,U mask,const U* counts,const U* ids,U cap,const U* map,
                           U* out,U* next,U limit
#ifdef PACK97
                           ,U base97
#endif
                           ){
    U cell=blockIdx.y*256+blockIdx.z;
    U off=blockIdx.x*blockDim.x+threadIdx.x;
#ifdef SCATTER_IDS
    U n=min(8*cap,counts[cell]);
#ifdef DIRECT45
    if(blockIdx.x*blockDim.x>=n)return;
#else
    if((off&~31u)>=n)return;
#endif
    U i=off<n?ids[cell_offset(cell,off)]:0;
#else
    U n=8*min(cap,counts[cell]);
#ifdef DIRECT45
    if(blockIdx.x*blockDim.x>=n)return;
#else
    if((off&~31u)>=n)return;
#endif
    U i=off<n?ids[cell*cap*8+off]:0;
#endif
#ifdef PACK97
    // Padding lanes still participate in both DIRECT45 barriers.
    U high=off<n?ids[8*4096u*cap+cell*cap*4+(off>>1)]:0;
    U x=unpack97(i,high>>(16*(off&1u)),blockIdx.z);
    i=base97+(blockIdx.y<<24)+(i&0xffffffu);
#elif defined(SAVE40) && (SAVE40 & 2)
    U x=off<n?ids[(4096u+cell)*cap*8+off]:0;
#else
    U x=hash_ep<1>(key,i,mask);
#endif
    bool keep=off<n && ((map[x>>5]>>(x&31))&1u);
    U bits=__ballot_sync(~0u,keep);
#ifdef DIRECT45
#ifndef ROUTE_V1
#error "DIRECT45 requires routed seed IDs"
#endif
    // A uniform block can exit above. In a partial block empty warps
    // participate until all survivor stores have become visible.
    __shared__ U kept[256],count;
    U t=threadIdx.x,lane=t&31;
    if(!t)count=0;
    __syncthreads();
    U start=lane?0:atomicAdd(&count,__popc(bits));
    start=__shfl_sync(~0u,start,0);
    if(keep)kept[start+__popc(bits&((1u<<lane)-1))]=i;
    __syncthreads();
#ifndef SUM75
    if(!t && count)atomicAdd(next,count);
#endif
    if(t<count)send_u2(key,kept[t],out,next,limit);
#else
    if(!bits)return;
    U lane=threadIdx.x&31;
#ifdef ROUTE_V1
#ifndef SUM75
    if(!lane)atomicAdd(next,__popc(bits));
#endif
    if(keep)send_u2(key,i,out,next,limit);
#else
    U base=lane==0?atomicAdd(next,__popc(bits)):0;
    base=__shfl_sync(~0u,base,0);
    U pos=base+__popc(bits&((1u<<lane)-1));
    if(keep && pos<limit)out[pos]=i;
#endif
#endif
}
#ifdef CACHE41
#include "suffix41.cuh"
#endif
#ifdef FLAT76
#if !defined(CACHE41) || !defined(ROUTE_V1) || defined(SUM75) || defined(AGAIN45) || !defined(COMPACT_V)
#error "FLAT76 needs routed split prefixes and compact V"
#endif
#ifndef ILP76
#define ILP76 4
#endif
static_assert(FLAT76>=1 && FLAT76<=3);
// The completed partner map is immutable. One warp owns a contiguous
// prefix tile. A ballot writes each U word once without a packet buffer.
template<int side,U B> __global__ void direct76(Key key,const U* __restrict__ live,
        const U* __restrict__ map,U* out,U* next,U limit){
    constexpr U tile=32*B;
    U lane=threadIdx.x&31;
    U base=(blockIdx.x*blockDim.x+(threadIdx.x&~31u))*B;
    if constexpr(!side){
        U ep[B],word[B];
        #pragma unroll
        for(U j=0;j<B;j++){
            ep[j]=hash_ep<0>(key,base+32*j+lane,~0u);
            word[j]=map[ep[j]>>5];
        }
        #pragma unroll
        for(U j=0;j<B;j++){
            U bits=__ballot_sync(~0u,(word[j]>>(ep[j]&31))&1u);
            if(!lane)out[(base>>5)+j]=bits;
        }
    }else{
        __shared__ unsigned char offsets[256*B];
        auto* ids=offsets+(threadIdx.x>>5)*tile;
        U n=pack_v<B,2>(live,base,0,tile,ids);
        __syncwarp();
        for(U j=0;j<n;j+=32){
            U id=j+lane<n?base+ids[j+lane]:0;
            bool take=false;
            if(j+lane<n){
                U ep=hash_ep<1>(key,id,~0u);
                take=(map[ep>>5]>>(ep&31))&1u;
            }
            U bits=__ballot_sync(~0u,take);
            if(!lane && bits)atomicAdd(next,__popc(bits));
            if(take)send_u2(key,id,out,next,limit);
        }
    }
}
#endif
#ifdef REPLAY78
#include "replay78.cuh"
#endif
#ifdef TIME77
#if U41!=256 || !defined(CACHE41) || defined(AGAIN45) || defined(FLAT76) || defined(VOLUME76)
#error "TIME77 expects the eight U windows of compact45"
#endif
static float prefix77[3];
#endif
#ifdef CP109
#include "tape109.cuh"
#endif
#ifdef CP118
#include "v118.cuh"
#endif
template<int side> void process(Key key,L n,U shift,U cap,U* live,U* counts,uint4* data,
                                 U* map,U *out,cudaEvent_t *e,U* next=nullptr,U limit=0){
#ifdef CP118
    if constexpr(side==1){
        if(n!=(1ull<<32) || shift!=24 || !next || !live)exit(3);
        v118::run(key,data,live,map,out,e,next,limit);
        return;
    }
#endif
#ifdef CP109
    if constexpr(!side){
        if(n!=(1ull<<32) || shift!=24 || next || live)exit(3);
        tape109::run(key,data,map,out,e);
        return;
    }
#endif
#ifdef TIME77
    static cudaEvent_t cuts77[17]={};
    if constexpr(!side){
        if(!cuts77[0])for(auto& cut:cuts77)CU(cudaEventCreate(&cut));
    }
#endif
    CU(cudaMemset(map,0,n/8));
    L window=n/STAGE_PASSES, chunk=std::min(1ull<<28,window);
    L splitEnd=n;
#ifdef CACHE41
    if(n!=(1ull<<32) || shift!=24 || bool(next)!=bool(side))exit(3);
    Saved41<side> saved(data);
    splitEnd=saved.end;
#endif
    U firstCap=cap;
#ifdef SMALL45
#if V41!=384 || !defined(CACHE41)
#error "SMALL45 is intended for the 128-slab V prefix"
#endif
    // Capacity misses follow queue_stage's exact direct mark path.
    if constexpr(side)firstCap=std::min(cap,180224u);
#endif
#ifdef HALF46
    firstCap*=2;
#endif
    for(L start=0;start<splitEnd;start+=window){
    CU(cudaMemset(counts,0,256*4));
    for(L i=start;i<std::min(start+window,splitEnd);i+=chunk)
        queue_stage<side><<<std::min(U(CTAS),std::max(1u,U(chunk>>16))),256>>>(key,U(i),U(chunk),U(n-1),shift,live,counts,data,firstCap,map);
    CU(cudaGetLastError());
    CU(cudaEventRecord(e[0]));
    for(U i=0;i<256;i+=16) consume<<<dim3((firstCap+255)/256,16),256>>>(i,shift,counts,data,firstCap,map);
    }
    CU(cudaGetLastError());
#ifdef CACHE41
    if constexpr(Saved41<side>::slabs!=0)saved.mark(key,live,counts,map);
#endif
    CU(cudaEventRecord(e[1]));
    if(next) {
#ifdef ROUTE_V1
        CU(cudaMemset(next,0,(routeGroups+2)*4));
#else
        CU(cudaMemset(next,0,4));
        data+=limit/4;
#endif
    }else{
#if CLEAR78==1 || CLEAR78==2
        CU(cudaMemset(out,(CLEAR78&1)?255:0,splitEnd/8));
        CU(cudaMemset(out+(splitEnd>>5),(CLEAR78&2)?255:0,(n-splitEnd)/8));
#elif CLEAR78==3
        CU(cudaMemset(out,255,n/8));
#else
        CU(cudaMemset(out,0,n/8));
#endif
    }
    U span=U(n/256);
    // Each of 16 x 256 cells has expected span/2048 packets.
#ifdef PACK97
    constexpr U packetBytes=side?48:32;
#elif defined(ID_ONLY)
    constexpr U packetBytes=32;
#else
    constexpr U packetBytes=64;
#endif
    // Reuse prepass payload for records and their masks. If no full warp
    // fits on reduced graphs, route spills everything directly, still exact.
    U cap2=std::min(U((48ull*256*cap)/(4096*(packetBytes+1))),span/2048+span/32768+4)&~3u;
#ifdef KEEP77
    if constexpr(!side){
        if(4096ull*cap2*(16+KEEP77)>Saved41<0>::space42)exit(3);
    }
#endif
#ifdef CELL_MAJOR
    if(8*cap2!=69664){fprintf(stderr,"unexpected capacity");exit(3);}
#endif
#ifdef SAVE40
    // Both planes occupy the transient ID region ahead of the V output.
    if(4096ull*64*cap2>4ull*1300000000 || 4096ull*64*cap2>48ull*256*cap){
        fprintf(stderr,"endpoint reuse exceeds transient region");exit(3);
    }
#endif
#ifdef PACK97
    if(next && (packetBytes!=48 || side!=1 || limit%4 ||
#else
    if(next && (packetBytes!=32 || side!=1 || limit%4 ||
#endif
#ifdef ROUTE_V1
        4096ull*packetBytes*cap2>4ull*1300000000)){
#else
        4ull*limit+4096ull*packetBytes*cap2>48ull*256*cap)){
#endif
        fprintf(stderr,"invalid direct output layout\n"); exit(3);
    }
#ifndef HOT_SLABS
    unsigned char *flags=reinterpret_cast<unsigned char*>(data)+4096ull*packetBytes*cap2;
#endif
#ifdef CACHE41
    if constexpr(Saved41<side>::slabs!=0)saved.lookup(key,counts,map,out,next,limit);
#endif
#ifdef FLAT76
    if constexpr(FLAT76&(1<<side)){
        constexpr U B=ILP76;
        static_assert(B==1 || B==2 || B==4 || B==8);
        static_assert(Saved41<side>::end%(256*B)==0 && Saved41<side>::end>0);
        direct76<side,B><<<U(splitEnd/(256*B)),256>>>(key,live,map,out,next,limit);
        CU(cudaGetLastError());
        CU(cudaEventRecord(e[2]));
        return;
    }
#endif
#ifdef AGAIN45
    // After lookup the retained suffix is dead. Route the earlier IDs
    // again and retain both fields to avoid hashing during lookup.
    if constexpr((AGAIN45&(1<<side))!=0){
        Saved41<side,true> prefix(data);
        prefix.mark(key,live,counts,map);
        prefix.lookup(key,counts,map,out,next,limit);
#ifdef SUM75
        if constexpr(side){
            sum75<<<1,256>>>(next);
            CU(cudaGetLastError());
        }
#endif
        CU(cudaEventRecord(e[2]));
        return;
    }
#endif
#ifdef VOLUME76
    L packets76=0;
#endif
    for(L i=0;i<splitEnd;i+=16ull*span){
#ifdef TIME77
        if constexpr(!side)CU(cudaEventRecord(cuts77[2*(i>>28)]));
#endif
        CU(cudaMemset(counts,0,4096*4));
#ifdef SCATTER_IDS
        scatter_ids<side><<<(16*span+255)/256,256>>>(key,U(i),U(n-1),shift,span,live,counts,(U*)data,cap2,map,out,next,limit);
#else
        route<side><<<dim3(std::min(U(ORDER_CTA),std::max(1u,span>>16)),16),256>>>(key,U(i),U(n-1),shift,span,live,counts,data,cap2,map,out,next,limit);
#ifdef VOLUME76
        if constexpr(!side){
            U host76[4096];
            CU(cudaMemcpy(host76,counts,sizeof(host76),cudaMemcpyDeviceToHost));
            for(U q:host76)packets76+=std::min(q,cap2);
        }
#endif
#endif
        CU(cudaGetLastError());
#ifdef TIME77
        if constexpr(!side)CU(cudaEventRecord(cuts77[2*(i>>28)+1]));
#endif
        if(!cap2) continue;
        if(next){
            direct_ids<<<dim3((8*cap2+255)/256,16,256),256>>>(key,U(n-1),counts,(const U*)data,cap2,map,out,next,limit
#ifdef PACK97
                ,U(i)
#endif
                );
            CU(cudaGetLastError());
            continue;
        }
#ifdef MASK78
        static_assert(MASK78==ORDER_SLABS);
        unsigned char* hits78p=reinterpret_cast<unsigned char*>(data)+4096ull*32*cap2;
        static_assert(MASK78>0 && 16%MASK78==0);
        lookup_mask<side><<<dim3((8*cap2+255)/256,16,256),256>>>(key,U(n-1),counts,(const uint2*)data,cap2,map,hits78p);
        CU(cudaGetLastError());
        write_mask<<<dim3((8*cap2+255)/256,256*MASK78,16/MASK78),256>>>(counts,(const uint2*)data,cap2,hits78p,out);
#elif defined(HOT_SLABS)
#ifdef REPLAY78
        if constexpr(!side){
            if((i>>28)==(window78&7)){
                replay78<8>(key,counts,(U*)data,cap2,map,U(i),window78);
                replay78<16>(key,counts,(U*)data,cap2,map,U(i),window78);
            }
        }
#endif
        hot_output<side><<<dim3((8*cap2+255)/256,256*HOT_SLABS,16/HOT_SLABS),256>>>(
            key,U(n-1),counts,(const U*)data,cap2,map,out,U(i));
#else
        lookup_mask<side><<<dim3((8*cap2+255)/256,16,256),256>>>(key,U(n-1),counts,(const uint2*)data,cap2,map,flags);
        CU(cudaGetLastError());
        write_mask<<<dim3((8*cap2+255)/256,256*ORDER_SLABS,16/ORDER_SLABS),256>>>(counts,(const uint2*)data,cap2,flags,out);
#endif
        CU(cudaGetLastError());
    }
#ifdef VOLUME76
    if constexpr(!side)fprintf(stderr,"packets76 %llu\n",packets76);
#endif
#ifdef SUM75
    if constexpr(side){
        sum75<<<1,256>>>(next);
        CU(cudaGetLastError());
    }
#endif
    CU(cudaEventRecord(e[2]));
#ifdef TIME77
    if constexpr(!side){
        CU(cudaEventSynchronize(e[2]));
        prefix77[1]=prefix77[2]=0;
        CU(cudaEventElapsedTime(&prefix77[0],e[1],cuts77[0]));
        for(int i=0;i<16;i++){
            float dt;
            CU(cudaEventElapsedTime(&dt,cuts77[i],i==15?e[2]:cuts77[i+1]));
            prefix77[1+(i&1)]+=dt;
        }
    }
#endif
}
#ifndef ORDERED_LIBRARY
int main(int argc,char**argv){
    if(argc<6 || argc>8){
        fprintf(stderr,"usage: split BITS K0 K1 K2 K3 [reps] [outputPrefix]\n"); return 1;
    }
    const L b=number(argv[1]), reps=argc>6?number(argv[6]):1;
    if(b<16||b>32||!reps||reps>1000000) return 1;
    Key k={number(argv[2],16),number(argv[3],16),number(argv[4],16),number(argv[5],16)};
    const L n=1ull<<b;
    const U shift=U(b-8), cap=U((n>>12)*CAP_PCT/100/STAGE_PASSES+16);
    cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"split device=%s bits=%llu cap=%u burst=%u allocation_bytes=%llu\n",prop.name,b,cap,U(BURST),48ull*256*cap+3*n/8+16384+8);
    U *counts=allocate<U>(4096), *map=allocate<U>(n/32);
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
        printf("{\"bits\":%llu,\"rep\":%u,\"burst\":%u,\"ctas\":%u,\"u_count\":%llu,\"v_count\":%llu,\"scatter_u_ms\":%.4f,\"bitmap_u_ms\":%.4f,\"route_gather_u_ms\":%.4f,\"scatter_v_ms\":%.4f,\"bitmap_v_ms\":%.4f,\"route_gather_v_ms\":%.4f,\"u_ms\":%.4f,\"uv_ms\":%.4f}\n",b,r,U(BURST),U(CTAS),uc,vc,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7]);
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
