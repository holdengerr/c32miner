#pragma once
#include <algorithm>
#if !defined(AUDIT_MAPS) || !defined(GATHER67) || defined(TRACE69) || defined(REUSE69) || defined(BINMARK68) || defined(READ68)
#error "replay the all68 production visitor in a separate audit"
#endif
// Only dead packets and flags are changed. The original survivor maps
// and the compact sparse input remain untouched.
namespace order69 {
using Byte=unsigned char;
constexpr U cap=4480,N=256*cap,words=1<<19;
static_assert(halves::routeBins==256 && MAX_CAP==cap && VISIT_THREADS==256);
struct Input { U value,hit; };
template<class T>
void copy(T* dev,T* host,bool upload){
    size_t pitch=cap*sizeof(T);
    if(upload){CK(cudaMemcpy2D(dev,pitch*256,host,pitch,pitch,256,cudaMemcpyHostToDevice));}
    else{CK(cudaMemcpy2D(host,pitch,dev,pitch*256,pitch,256,cudaMemcpyDeviceToHost));}
}
inline void run(halves::Local& a,int side,U p,const std::string& stem){
    CK(cudaSetDevice(0));
    U head=p*cap;
    std::vector<U> counts(65536),reference(words),bits(words);
    std::vector<uint4> e0(N);
    std::vector<uint2> e1(N);
    std::vector<Byte> old(N),flags(N),expected(N);
    CK(cudaMemcpy(counts.data(),a.counts,65536*4,cudaMemcpyDeviceToHost));
    copy(a.buf.e0+head,e0.data(),false);
    copy(a.buf.e1+head,e1.data(),false);
    copy(a.buf.flags+head,old.data(),false);
    std::vector<Input> src(N*8),tmp(cap*8);
    U total=0;
    for(U cell=0;cell<256;cell++){
        U n=counts[cell*256+p];
        if(n>cap)throw std::runtime_error("order capacity");
        total+=n;
        for(U j=cell*cap;j<cell*cap+n;j++){
            Byte packet[24];
            memcpy(packet,&e0[j],16);memcpy(packet+16,&e1[j],8);
            for(U k=0;k<8;k++){
                U x=0;memcpy(&x,packet+3*k,3);
                src[8*j+k]={x,(old[j]>>k)&1u};
                reference[x>>5]|=1u<<((x&31)^1u);
            }
        }
    }
    std::ofstream out(stem+"."+std::to_string(side)+".order");
    out<<p<<" "<<total<<"\n";
    auto b=a.buf;
    auto measure=[&](bool query){
        auto launch=[&](){
            dim3 grid((cap+255)/256,256,1);
            if(query){
                halves::visit<true><<<grid,256>>>(p,24,a.counts,b,cap,a.incoming);
            }else{
                halves::visit<false><<<grid,256>>>(p,24,a.counts,b,cap,a.map);
            }
        };
        cudaEvent_t x,y;
        CK(cudaEventCreate(&x));CK(cudaEventCreate(&y));
        double elapsed=0;
        for(int trial=-2;trial<16;trial++){
            if(!query)CK(cudaMemset(a.map+words*p,0,words*4));
            CK(cudaEventRecord(x));launch();CK(cudaGetLastError());CK(cudaEventRecord(y));
            CK(cudaEventSynchronize(y));
            float ms;CK(cudaEventElapsedTime(&ms,x,y));
            if(trial>=0)elapsed+=ms;
        }
        CK(cudaEventDestroy(x));CK(cudaEventDestroy(y));
        if(query){
            copy(b.flags+head,flags.data(),false);
            for(U cell=0;cell<256;cell++){
                U n=counts[cell*256+p];
                if(memcmp(flags.data()+cell*cap,expected.data()+cell*cap,n))throw std::runtime_error("order flags");
            }
        }else{
            CK(cudaMemcpy(bits.data(),a.map+words*p,words*4,cudaMemcpyDeviceToHost));
            if(bits!=reference)throw std::runtime_error("order bitmap");
        }
        return elapsed/16;
    };
    // Codes 1,2,3 mean full cell with a staggered start, consecutive
    // packets, or both. Retain the same number of positions in every cell.
    for(U code:{0u,32u,256u,cap,1u,2u,3u,3u,2u,1u,cap,256u,32u,0u}){
        U group=(code>0 && code<4)?cap:code;
        U marked=0;
        for(U cell=0;cell<256;cell++){
            U n=counts[cell*256+p];
            std::copy_n(src.data()+cell*cap*8,n*8,tmp.data());
            if(group){
                for(U k=0;k<n;k+=group)
                    std::sort(tmp.begin()+k*8,tmp.begin()+std::min(k+group,n)*8,
                              [](Input x,Input y){return x.value<y.value;});
            }
            if(n && (code==1 || code==3)){
                U shift=((cell*2654435761u)%n)&~31u;
                std::rotate(tmp.begin(),tmp.begin()+8*shift,tmp.begin()+8*n);
            }
            for(U j=0;j<n;j++){
                U offset=cell*cap+j,start=j&~31u,lanes=std::min(32u,n-start);
                Byte packet[24];expected[offset]=0;
                U first=0;
                for(U k=0;k<8;k++){
                    auto v=tmp[group && code!=2 && code!=3?start*8+k*lanes+(j-start):8*j+k];
                    if(!k)first=v.value;
                    if(!k||v.value!=first)marked++;
                    memcpy(packet+3*k,&v.value,3);
                    expected[offset]|=v.hit<<k;
                }
                memcpy(&e0[offset],packet,16);memcpy(&e1[offset],packet+16,8);
            }
        }
        copy(b.e0+head,e0.data(),true);copy(b.e1+head,e1.data(),true);
        double q=measure(true),m=measure(false);
        out<<code<<" "<<marked<<" "<<q<<" "<<m<<"\n";
    }
    out.close();if(!out)throw std::runtime_error("order report");
}
}
