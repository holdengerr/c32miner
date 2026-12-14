#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
// NVML board counters. No application clocks changed by this code.
// Take endpoints after both devices have completed each phase.
namespace phase29 {
using Energy=unsigned long long;
struct Device;
using Handle=Device*;
template<int N> class DeviceMeter {
    static_assert(N==1 || N==2);
#ifdef _WIN32
    HMODULE lib=nullptr;
#else
    void* lib=nullptr;
#endif
    Handle dev[2]{};
    using Query=int(*)(Handle,Energy*);
    Query read=nullptr;
    std::chrono::steady_clock::time_point origin=std::chrono::steady_clock::now();
    struct Sample {long long us,span;Energy mj[2];} sample[4]{};
    template<class T> T get(const char* name){
#ifdef _WIN32
        auto p=reinterpret_cast<T>(GetProcAddress(lib,name));
#else
        auto p=reinterpret_cast<T>(dlsym(lib,name));
#endif
        if(!p)throw std::runtime_error(name);
        return p;
    }
    static void check(int rc){
        if(rc)throw std::runtime_error("NVML error "+std::to_string(rc));
    }
    long long time_us() const{
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-origin).count();
    }
public:
    DeviceMeter(){
#ifdef _WIN32
        lib=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        lib=dlopen("libnvidia-ml.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if(!lib)throw std::runtime_error("NVML unavailable");
        check(get<int(*)()>("nvmlInit_v2")());
        auto byPCI=get<int(*)(const char*,Handle*)>("nvmlDeviceGetHandleByPciBusId_v2");
        read=get<Query>("nvmlDeviceGetTotalEnergyConsumption");
        for(int i=0;i<N;i++){
            char pci[32];
            CK(cudaDeviceGetPCIBusId(pci,sizeof(pci),i));
            check(byPCI(pci,&dev[i]));
        }
        if(N==2 && dev[0]==dev[1])throw std::runtime_error("duplicate meter");
    }
    void take(int j){
        auto& s=sample[j];
        auto start=time_us();
        for(int i=0;i<N;i++)check(read(dev[i],s.mj+i));
        s.span=time_us()-start;
        s.us=start+s.span/2;
    }
    void printSolo(){
        static_assert(N==1);
        printf("],\"phase74\":[");
        for(int i=0;i<4;i++){
            const auto& s=sample[i];
            printf("%s[%lld,%lld,%llu]",i?",":"",s.us,s.span,s.mj[0]);
        }
    }
    void append(std::string& row){
        static_assert(N==2);
        if(row.empty() || row.back()!='}')throw std::runtime_error("meter output");
        std::ostringstream out;
        out<<",\"phase29\":[";
        for(int i=0;i<4;i++){
            auto& s=sample[i];
            if(i)out<<',';
            out<<'['<<s.us<<','<<s.span<<','<<s.mj[0]<<','<<s.mj[1]<<']';
        }
        row.pop_back();
        row+=out.str()+"]}";
    }
};
using Meter=DeviceMeter<2>;
}
