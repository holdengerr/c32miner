// Diagnostic only. The production U buffer is never a replay destination.
#if !defined(CACHE41) || !defined(EXPAND42) || !defined(ID_ONLY) || defined(HALF76) || defined(KEEP77) || defined(AGAIN45) || U41!=256
#error "REPLAY78 needs compact45 packet layout"
#endif
static float times78[2][5];
static unsigned long long hits78;
static U window78;
template<int H,int mode>
__global__ void experiment78(Key key,const U* counts,const U* ids,U cap,const U* map,
                             U base,U* out,const uint2* known,uint2* trace){
    U slab=blockIdx.z*H+blockIdx.y%H;
    U cell=slab*256+blockIdx.y/H;
    U off=blockIdx.x*256+threadIdx.x, lane=threadIdx.x&31;
    if(off>=8*cap)return; // cap is divisible by four, so warp uniform
    U pos=cell*cap*8+off;
    bool valid=off<8*min(cap,counts[cell]);
    U id=0,x=0;
    bool hit=false;
    if(valid){
        id=ids[pos];
        x=hash_ep<0>(key,id,~0u);
        if constexpr(mode&1)hit=(known[pos>>5].x>>lane)&1;
        else hit=(map[x>>5]>>(x&31))&1u;
    }
    // Retain all hash bits, plus exact survivor masks for every warp.
    if constexpr(mode!=4){
        U bits=__ballot_sync(~0u,hit);
        U check=__reduce_xor_sync(~0u,x^id);
        if(!lane)trace[pos>>5]=make_uint2(bits,check);
    }
    if constexpr(!(mode&2)){
        if(hit)atomicOr(out+((id-base)>>5),1u<<(id&31));
    }
}
__global__ void verify78(const uint2* a,const uint2* b,const U* out,const U* ref,
                          U n,U* status78,bool masks,bool writes,bool tally){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        if(masks && (a[i].x!=b[i].x || a[i].y!=b[i].y))atomicOr(status78,1);
        if(tally){
            U h=__reduce_add_sync(~0u,__popc(a[i].x));
            if(!(threadIdx.x&31))atomicAdd(status78+1,h);
        }
    }
    if(writes && i<(1u<<23) && out[i]!=ref[i])atomicOr(status78,2);
}
template<int H> void replay78(Key key,const U* counts,U* ids,U cap,const U* map,U base,U serial){
    // The routed window occupies < 1.1 GiB at the start of the dead suffix
    // arena. Scratch begins at 2 GiB. Only one U window is replayed per graph.
    U n=4096*cap/4;
    if(cap%4 || cap>9000 || cap<8192 || 3ull*(1ull<<30)>Saved41<0>::space42)exit(3);
    U* ref=ids+(1u<<29);
    U* out=ref+(1u<<23);
    auto known=reinterpret_cast<uint2*>(out+(1u<<23));
    auto trace=known+n;
    U* status78=reinterpret_cast<U*>(trace+n);
    CU(cudaMemset(status78,0,8));
    CU(cudaMemset(ref,0,1u<<25));
    dim3 grid((8*cap+255)/256,256*H,16/H);
    experiment78<H,0><<<grid,256>>>(key,counts,ids,cap,map,base,ref,nullptr,known);
    CU(cudaGetLastError());
    verify78<<<n/256,256>>>(known,nullptr,out,ref,n,status78,false,false,true);
    cudaEvent_t a,b;
    CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));
    for(int r=0;r<5;r++){
        int mode=(serial+((serial&1)?4-r:r))%5;
        CU(cudaMemset(out,0,1u<<25));
        CU(cudaMemset(trace,0xff,n*sizeof(uint2)));
        CU(cudaEventRecord(a));
        #define RUN78(M) case M: experiment78<H,M><<<grid,256>>>(key,counts,ids,cap,map,base,out,known,trace);break
        switch(mode){RUN78(0);RUN78(1);RUN78(2);RUN78(3);RUN78(4);}
        #undef RUN78
        CU(cudaGetLastError());
        CU(cudaEventRecord(b));
        verify78<<<n/256,256>>>(known,trace,out,ref,n,status78,mode!=4,!(mode&2),false);
        CU(cudaEventSynchronize(b));
        CU(cudaEventElapsedTime(&times78[H==16][mode],a,b));
    }
    U status[2];
    CU(cudaMemcpy(status,status78,8,cudaMemcpyDeviceToHost));
    if(status[0] || !status[1] || (H==16 && status[1]!=hits78))throw std::runtime_error("replay78 mismatch");
    hits78=status[1];
    CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));
}
