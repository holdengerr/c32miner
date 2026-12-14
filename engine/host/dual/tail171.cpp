// Linux x86-64. g++ -O3 -mavx2 -std=c++17 -pthread tail171.cpp -o tail171
// Input is a sequence of little-endian natural uint32 IDs after an even trim.
#include <charconv>
#include <cstring>
#include <iomanip>
#define main unused_main169
#include "tail169.cpp"
#undef main

namespace {
using Key = std::array<u64,4>;
#if defined(__AVX2__)
using Vec = u64 __attribute__((vector_size(32)));
constexpr size_t lanes = 4;
inline Vec broadcast171(u64 a) {return Vec{a,a,a,a};}
#else
using Vec = u64;
constexpr size_t lanes = 1;
inline Vec broadcast171(u64 a) {return a;}
#endif

template<unsigned n> inline Vec rol171(Vec v) { return (v<<n)|(v>>(64-n)); }
inline void mix171(Vec& a,Vec& b,Vec& c,Vec& d) {
    a+=b; c+=d;
    b=rol171<13>(b)^a; d=rol171<16>(d)^c;
    a=rol171<32>(a)+d; c+=b;
    b=rol171<17>(b)^c; d=rol171<21>(d)^a;
    c=rol171<32>(c);
}
inline Vec hash171(const Key& k,Vec m) {
    Vec a=broadcast171(k[0]),b=broadcast171(k[1]);
    Vec c=broadcast171(k[2]),d=broadcast171(k[3])^m;
    mix171(a,b,c,d); mix171(a,b,c,d);
    a^=m; c^=broadcast171(255);
    mix171(a,b,c,d); mix171(a,b,c,d); mix171(a,b,c,d); mix171(a,b,c,d);
    return a^b^c^d;
}

template<size_t N>
inline void block171(const Key& k,const u32 *ids,Edge *edges) {
    u64 msg[lanes]={},u[lanes],v[lanes];
    for(size_t j=0;j<N;++j) msg[j]=u64(ids[j])<<1;
    Vec m;
    std::memcpy(&m,msg,sizeof m);
    const Vec hu=hash171(k,m),hv=hash171(k,m|broadcast171(1));
    std::memcpy(u,&hu,sizeof hu);
    std::memcpy(v,&hv,sizeof hv);
    for(size_t j=0;j<N;++j) edges[j]={ids[j],u32(u[j]),u32(v[j])};
}

std::vector<u32> load171(const char* file) {
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("cannot open IDs");
    const auto bytes=std::streamoff(f.tellg());
    if(bytes<0 || bytes%4 || bytes/4>=nil) throw std::runtime_error("invalid ID file size");
    std::vector<u32> ids(static_cast<size_t>(bytes/4));
    f.seekg(0);
    if(bytes && !f.read(reinterpret_cast<char*>(ids.data()),bytes))
        throw std::runtime_error("short ID read");
    return ids;
}

double ms171(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
}

int main(int argc,char **argv) try {
    const bool dump=argc==7 && std::string(argv[6])=="--dump";
    if(argc!=6 && !dump) throw std::runtime_error("usage: tail171 FILE K0 K1 K2 K3 [--dump]");
    Key k{};
    for(unsigned i=0;i<4;++i) {
        const char* s=argv[i+2];
        if(std::strlen(s)!=16) throw std::runtime_error("expected 16 hex digits per key");
        auto parsed=std::from_chars(s,s+16,k[i],16);
        if(parsed.ec!=std::errc{} || parsed.ptr!=s+16) throw std::runtime_error("invalid hex key");
    }
    const auto start=Clock::now();
    auto ids=load171(argv[1]);
    const auto loaded=Clock::now();
    const size_t n=ids.size();
    std::vector<Edge> edges(n);
    size_t i=0;
    for(;i+lanes<=n;i+=lanes) block171<lanes>(k,ids.data()+i,edges.data()+i);
    for(;i<n;++i) block171<1>(k,ids.data()+i,edges.data()+i);
    std::vector<u32>().swap(ids);
    const auto built=Clock::now();
    if(dump) {
        if(n) std::cout.write(reinterpret_cast<const char*>(edges.data()),n*sizeof(Edge));
        if(!std::cout.flush()) throw std::runtime_error("dump failed");
        return 0;
    }
    Tail t(std::move(edges),false);
    const auto indexed=Clock::now();
    t.run();
    if(!std::cout.flush()) throw std::runtime_error("proof write failed");
    const auto done=Clock::now();
    std::cerr<<std::setprecision(12)<<"{\"wave_ms\":"<<t.first48_ms<<",\"wave_counts\":[";
    for(int j=0;j<48;++j) std::cerr<<(j?",":"")<<t.wave_counts[j];
    std::cerr<<"],\"records\":"<<n<<",\"proofs\":"<<t.proofs<<",\"visits\":"<<t.visits
             <<",\"read_ms\":"<<ms171(start,loaded)<<",\"rebuild_ms\":"<<ms171(loaded,built)
             <<",\"index_ms\":"<<ms171(built,indexed)<<",\"search_ms\":"<<ms171(indexed,done)
             <<",\"lanes\":"<<lanes<<"}\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
