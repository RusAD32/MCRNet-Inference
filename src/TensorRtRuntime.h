#pragma once
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#include "WindowsGpuLibrary.h"
#else
#include <dlfcn.h>
#endif
namespace dereverb {
// Retain the exact TensorRT ABI library until its ORT session is destroyed.
class TensorRtRuntime {
public:
    TensorRtRuntime(const TensorRtRuntime&)=delete;
    TensorRtRuntime& operator=(const TensorRtRuntime&)=delete;
    TensorRtRuntime(){
#if defined(_WIN32)
        library=loadOptionalGpuLibrary(L"nvinfer_10.dll");
        if(library)versionFunction=reinterpret_cast<int(*)()>(GetProcAddress(library,"getInferLibVersion"));
#else
        library=dlopen("libnvinfer.so.10",RTLD_NOW|RTLD_LOCAL);
        if(library)versionFunction=reinterpret_cast<int(*)()>(dlsym(library,"getInferLibVersion"));
#endif
        if(!library || !versionFunction){close();throw std::runtime_error("TensorRT 10 runtime is unavailable");}
        version=std::to_string(versionFunction());
    }
    ~TensorRtRuntime(){close();}
    std::string version;
private:
    int(*versionFunction)()=nullptr;
#if defined(_WIN32)
    HMODULE library=nullptr;
#else
    void* library=nullptr;
#endif
    void close(){if(library){
#if defined(_WIN32)
        FreeLibrary(library);
#else
        dlclose(library);
#endif
        library=nullptr;}}
};
}
