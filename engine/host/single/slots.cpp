#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdexcept>
#include <cstdlib>
// The parent keeps the anonymous mapping alive. Both clients hold their
// own views for the lifetime of one batch. No persisted cross-batch state.
extern "C" void* slots115(){
    const char* name=std::getenv("C32_MAPPING115");
    if(!name) throw std::runtime_error("missing parent mapping");
    auto h=OpenFileMappingA(FILE_MAP_ALL_ACCESS,FALSE,name);
    if(!h)throw std::runtime_error("mapping open failed");
    void* p=MapViewOfFile(h,FILE_MAP_ALL_ACCESS,0,0,3ull<<25);
    CloseHandle(h);
    if(!p)throw std::runtime_error("mapping view failed");
    return p;
}

#else
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// The parent creates an anonymous memfd and passes the descriptor to both children.
extern "C" void* slots115(){
    const char* name=std::getenv("C32_MAPPING115");
    if(!name) throw std::runtime_error("missing parent mapping");
    int fd=std::stoi(name);
    struct stat info;
    if(fstat(fd,&info) || info.st_size!=(3ull<<25))
        throw std::runtime_error("invalid slot descriptor");
    void* p=mmap(nullptr,info.st_size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(p==MAP_FAILED) throw std::runtime_error("mapping view failed");
    return p;
}
#endif
