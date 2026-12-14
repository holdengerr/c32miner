#pragma once
#if !defined(AUDIT_MAPS) || !defined(GATHER67) || !defined(MARK37) || defined(STRIPE37) || defined(TAG63) || defined(INTER52) || defined(ENDS61)
#error "locality69 uses linear 24-bit packets with first-lane suppression"
#endif
namespace locality69 {
static_assert(halves::routeBins==256 && MAX_CAP==4480 && halves::cells==65536);
struct Row { U x[13]; };
constexpr U bytes=18432*4;
template<U group>
__device__ __forceinline__ U first(U* set,U v){
    if constexpr(group==MAX_CAP){
        U mask=1u<<(v&31);
        return !(atomicOr(set+(v>>5),mask)&mask);
    }else{
        // At most eight distinct keys per packet, two slots per key.
        constexpr U mask=16*group-1;
        U j=(v*2654435761u)&mask;
        for(;;){
            U old=atomicCAS(set+j,~0u,v);
            if(old==~0u)return 1;
            if(old==v)return 0;
            j=(j+1)&mask;
        }
    }
}
__device__ __forceinline__ U leader(U active,U v){
    return __ffs(__match_any_sync(active,v))==int(threadIdx.x%32)+1;
}
template<U group>
__global__ void inspect(halves::Buffers b,const U* sizes,Row* out){
    extern __shared__ U tab[];
    constexpr U slots=group==MAX_CAP?18432:32*group;
    constexpr U field=group==32?7:group==256?9:11;
    U cell=blockIdx.x,n=sizes[cell],t=threadIdx.x;
    if(n>MAX_CAP)asm volatile("trap;");
    U* words=tab+(group==MAX_CAP?2048:16*group);
    U s=0,w=0,marked=0,qs=0,qw=0,ms=0,mw=0;
    for(U start=0;start<n;start+=group){
        for(U j=t;j<slots;j+=blockDim.x)tab[j]=group==MAX_CAP?0:~0u;
        __syncthreads();
        U active=__ballot_sync(~0u,start+t<n);
        for(U j=start+t;j<min(start+group,n);j+=blockDim.x){
            U idx=cell*MAX_CAP+j;
            uint4 a=b.e0[idx];uint2 c=b.e1[idx];
            U x[8]={a.x&0xffffffu,(a.x>>24)|((a.y&65535u)<<8),(a.y>>16)|((a.z&255u)<<16),a.z>>8,
                    a.w&0xffffffu,(a.w>>24)|((c.x&65535u)<<8),(c.x>>16)|((c.y&255u)<<16),c.y>>8};
            #pragma unroll 1
            for(int k=0;k<8;k++){
                U sector=x[k]>>8,word=x[k]>>5;
                if constexpr(group==32){
                    bool valid=!k||x[k]!=x[0];
                    U mask=__ballot_sync(active,valid);
                    qs+=leader(active,sector);qw+=leader(active,word);
                    if(valid){
                        marked++;
                        ms+=leader(mask,sector);mw+=leader(mask,word);
                    }
                }
                s+=first<group>(tab,sector);
                w+=first<group>(words,word);
            }
        }
        __syncthreads();
    }
    for(int d=16;d;d>>=1){
        s+=__shfl_down_sync(~0u,s,d);w+=__shfl_down_sync(~0u,w,d);
        if constexpr(group==32){
            marked+=__shfl_down_sync(~0u,marked,d);
            qs+=__shfl_down_sync(~0u,qs,d);qw+=__shfl_down_sync(~0u,qw,d);
            ms+=__shfl_down_sync(~0u,ms,d);mw+=__shfl_down_sync(~0u,mw,d);
        }
    }
    U* r=out[cell].x;
    if constexpr(group==32){
        if(!t){r[0]=n;r[1]=8*n;r[2]=marked;r[3]=qs;r[4]=qw;r[5]=ms;r[6]=mw;}
    }
    if(!(t&31)){atomicAdd(r+field,s);atomicAdd(r+field+1,w);}
}
inline void trace(halves::Local* g,int side,const std::string& stem){
    for(int d=0;d<2;d++){
        CK(cudaSetDevice(d));
        auto &a=g[d];
        Row *out;
        CK(cudaMalloc(&out,halves::cells*sizeof(Row)));
        CK(cudaMemset(out,0,halves::cells*sizeof(Row)));
        CK(cudaFuncSetAttribute(inspect<MAX_CAP>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        inspect<32><<<halves::cells,32,4096>>>(a.buf,a.counts,out);
        CK(cudaGetLastError());
        inspect<256><<<halves::cells,256,32768>>>(a.buf,a.counts,out);
        CK(cudaGetLastError());
        inspect<MAX_CAP><<<halves::cells,256,bytes>>>(a.buf,a.counts,out);
        CK(cudaGetLastError());
        std::vector<Row> rows(halves::cells);
        CK(cudaMemcpy(rows.data(),out,rows.size()*sizeof(Row),cudaMemcpyDeviceToHost));
        CK(cudaFree(out));
        auto path=stem+"."+std::to_string(side)+std::to_string(d);
        std::ofstream file(path+".rows",std::ios::binary);
        file.write((char*)rows.data(),rows.size()*sizeof(Row));
        file.close();
        if(!file)throw std::runtime_error("trace rows");
        for(U cell:{0u,32791u,65535u}){
            U n=rows[cell].x[0];
            std::vector<uint4> v(n);std::vector<uint2> z(n);
            CK(cudaMemcpy(v.data(),a.buf.e0+cell*MAX_CAP,n*16,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(z.data(),a.buf.e1+cell*MAX_CAP,n*8,cudaMemcpyDeviceToHost));
            std::ofstream sample(path+"."+std::to_string(cell),std::ios::binary);
            for(U j=0;j<n;j++){sample.write((char*)&v[j],16);sample.write((char*)&z[j],8);}
            sample.close();
            if(!sample)throw std::runtime_error("trace sample");
        }
    }
}
}
