#pragma once
#include "OnnxRuntime.h"
#include <algorithm>
#include <atomic>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#define DEREVERB_CUDA_CALL WINAPI
#else
#include <dlfcn.h>
#define DEREVERB_CUDA_CALL
#endif
namespace dereverb {
// No CUDA toolkit link dependency. Only constructed on the opt-in loader after
// a CUDA session exists. The driver context is retained until all I/O is freed.
class CudaTransfers {
public:
    CudaTransfers(const CudaTransfers&)=delete;
    CudaTransfers& operator=(const CudaTransfers&)=delete;
    class Scope {
    public:
        explicit Scope(CudaTransfers& d):driver(d) {void* current=nullptr;driver.check(driver.getCurrent(&current));pushed=current!=driver.context;if(pushed)driver.check(driver.push(driver.context));}
        ~Scope(){if(pushed){void* previous=nullptr;driver.pop(&previous);}}
    private:CudaTransfers& driver;bool pushed=false;
    };
    explicit CudaTransfers(bool blocking=false) {
#if defined(_WIN32)
        library=LoadLibraryW(L"nvcuda.dll");
#else
        library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if(!library)throw std::runtime_error("CUDA driver is unavailable");
        try {
            retain=load<Retain>("cuDevicePrimaryCtxRetain");release=load<Release>("cuDevicePrimaryCtxRelease_v2");
            getCurrent=load<Get>("cuCtxGetCurrent");push=load<Push>("cuCtxPushCurrent_v2");pop=load<Get>("cuCtxPopCurrent_v2");
            h2d=load<H2D>("cuMemcpyHtoD_v2");d2h=load<D2H>("cuMemcpyDtoH_v2");errorName=load<Error>("cuGetErrorName");
            auto init=load<Init>("cuInit");check(init(0));
            check(retain(&context,0));
            if(blocking){
                streamCreate=load<StreamCreate>("cuStreamCreate");streamDestroy=load<StreamDestroy>("cuStreamDestroy_v2");
                streamSync=load<StreamDestroy>("cuStreamSynchronize");
                asyncH2D=load<AsyncH2D>("cuMemcpyHtoDAsync_v2");asyncD2H=load<AsyncD2H>("cuMemcpyDtoHAsync_v2");
                eventCreate=load<EventCreate>("cuEventCreate");eventRecord=load<EventRecord>("cuEventRecord");
                eventSync=load<EventSync>("cuEventSynchronize");eventDestroy=load<EventSync>("cuEventDestroy_v2");
                beginCapture=load<BeginCapture>("cuStreamBeginCapture_v2","cuStreamBeginCapture");endCapture=load<EndCapture>("cuStreamEndCapture");
                instantiate=load<Instantiate>("cuGraphInstantiateWithFlags");launch=load<GraphLaunch>("cuGraphLaunch");
                destroyGraph=load<GraphDestroy>("cuGraphDestroy");destroyExecutable=load<GraphDestroy>("cuGraphExecDestroy");
                Scope scope(*this);check(streamCreate(&stream,1));
            }
        }catch(...){if(context)release(0);close();throw;}
    }
    ~CudaTransfers(){if(stream){try{Scope scope(*this);streamDestroy(stream);}catch(...){}}if(context)release(0);close();}
    std::string cacheKey(){
        int version=0;char name[256]{};
        check(load<int(DEREVERB_CUDA_CALL*)(int*)>("cuDriverGetVersion")(&version));
        check(load<int(DEREVERB_CUDA_CALL*)(char*,int,int)>("cuDeviceGetName")(name,256,0));
        std::string key=name;for(auto& c:key)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')))c='_';
        return key+"-driver"+std::to_string(version);
    }
    void* nativeStream()const{return stream;}
    void drain() { if (stream) check(streamSync(stream)); }
    void* makeCompletionEvent(){if(!stream)return nullptr;void* e=nullptr;check(eventCreate(&e,1));return e;}
    void destroyEvent(void* e){if(e)eventDestroy(e);}
    void begin(){check(beginCapture(stream,1));}
    void* end(){void* graph=nullptr;check(endCapture(stream,&graph));return graph;}
    void abortCapture()noexcept{void* graph=nullptr;endCapture(stream,&graph);if(graph)destroyGraph(graph);}
    void* compileGraph(void* graph){void* executable=nullptr;const auto code=instantiate(&executable,graph,0);destroyGraph(graph);check(code);return executable;}
    void replay(void* executable){check(launch(executable,stream));}
    void destroyReplay(void* executable)noexcept{if(executable)destroyExecutable(executable);}
    std::unique_lock<std::mutex> lockSubmission()
    {
        std::unique_lock lock (submissionMutex, std::defer_lock);
        if (stream) lock.lock();
        return lock;
    }
    void recordCompletion(void* e){if(e)check(eventRecord(e,stream));}
    void synchronizeCompletion(void* e){if(e)check(eventSync(e));}
    void wait(void* e){recordCompletion(e);synchronizeCompletion(e);}
    void upload(void* dst,const void* src,size_t bytes){check(stream?asyncH2D(reinterpret_cast<uint64_t>(dst),src,bytes,stream):h2d(reinterpret_cast<uint64_t>(dst),src,bytes));}
    void download(void* dst,const void* src,size_t bytes){check(stream?asyncD2H(dst,reinterpret_cast<uint64_t>(src),bytes,stream):d2h(dst,reinterpret_cast<uint64_t>(src),bytes));}
private:
    using BeginCapture=int(DEREVERB_CUDA_CALL*)(void*,int);using EndCapture=int(DEREVERB_CUDA_CALL*)(void*,void**);
    using Instantiate=int(DEREVERB_CUDA_CALL*)(void**,void*,uint64_t);using GraphLaunch=int(DEREVERB_CUDA_CALL*)(void*,void*);using GraphDestroy=int(DEREVERB_CUDA_CALL*)(void*);
    using Init=int(DEREVERB_CUDA_CALL*)(unsigned);
    using StreamCreate=int(DEREVERB_CUDA_CALL*)(void**,unsigned);using StreamDestroy=int(DEREVERB_CUDA_CALL*)(void*);
    using AsyncH2D=int(DEREVERB_CUDA_CALL*)(uint64_t,const void*,size_t,void*);using AsyncD2H=int(DEREVERB_CUDA_CALL*)(void*,uint64_t,size_t,void*);
    using EventCreate=int(DEREVERB_CUDA_CALL*)(void**,unsigned);using EventRecord=int(DEREVERB_CUDA_CALL*)(void*,void*);using EventSync=int(DEREVERB_CUDA_CALL*)(void*);
    using Retain=int(DEREVERB_CUDA_CALL*)(void**,int);using Release=int(DEREVERB_CUDA_CALL*)(int);
    using Get=int(DEREVERB_CUDA_CALL*)(void**);using Push=int(DEREVERB_CUDA_CALL*)(void*);
    using H2D=int(DEREVERB_CUDA_CALL*)(uint64_t,const void*,size_t);using D2H=int(DEREVERB_CUDA_CALL*)(void*,uint64_t,size_t);
    using Error=int(DEREVERB_CUDA_CALL*)(int,const char**);
    Retain retain=nullptr;Release release=nullptr;Get getCurrent=nullptr,pop=nullptr;Push push=nullptr;
    std::mutex submissionMutex;
    H2D h2d=nullptr;D2H d2h=nullptr;Error errorName=nullptr;void* context=nullptr;
    StreamCreate streamCreate=nullptr;StreamDestroy streamDestroy=nullptr,streamSync=nullptr;void* stream=nullptr;
    AsyncH2D asyncH2D=nullptr;AsyncD2H asyncD2H=nullptr;
    EventCreate eventCreate=nullptr;EventRecord eventRecord=nullptr;EventSync eventSync=nullptr,eventDestroy=nullptr;
    BeginCapture beginCapture=nullptr;EndCapture endCapture=nullptr;Instantiate instantiate=nullptr;GraphLaunch launch=nullptr;
    GraphDestroy destroyGraph=nullptr,destroyExecutable=nullptr;
#if defined(_WIN32)
    HMODULE library=nullptr;
#else
    void* library=nullptr;
#endif
    template<class T>T load(const char* name,const char* fallback=nullptr){
#if defined(_WIN32)
        auto symbol=GetProcAddress(library,name);
#else
        auto symbol=dlsym(library,name);
#endif
        if(!symbol && fallback)return load<T>(fallback);
        if(!symbol)throw std::runtime_error(std::string("Missing CUDA driver function: ")+name);
        return reinterpret_cast<T>(symbol);
    }
    void check(int code){if(code){const char* name=nullptr;if(errorName)errorName(code,&name);throw std::runtime_error(std::string("CUDA transfer failed: ")+(name?name:std::to_string(code)));}}
    void close(){if(library){
#if defined(_WIN32)
        FreeLibrary(library);
#else
        dlclose(library);
#endif
        library=nullptr;}}
};

class CudaStateIo {
public:
    CudaStateIo(Ort::Session& s,std::shared_ptr<CudaTransfers> d,const std::vector<std::vector<int64_t>>& shapes,
                const std::vector<std::string>& inputNames,const std::vector<std::string>& outputNames,bool graphs=false,bool manual=false,
                const std::vector<std::vector<int64_t>>& outputShapes={},
                const std::vector<size_t>& outputPorts={},
                size_t recurrentStart=0,size_t recurrentCount=0,size_t previewFrames=0)
      :session(s),driver(std::move(d)),capture(manual),gpuMemory("Cuda",OrtDeviceAllocator,0,OrtMemTypeDefault),
       hostMemory("CudaPinned",OrtDeviceAllocator,0,OrtMemTypeCPUOutput),
       recurrentBegin(recurrentStart),recurrentEnd(recurrentCount?recurrentStart+recurrentCount:shapes.size()-1) {
        static std::atomic<uint64_t> ids{0};graphBase=ids.fetch_add(2);
        CudaTransfers::Scope scope(*driver);
        gpuAllocator=Ort::Allocator(session,gpuMemory);hostAllocator=Ort::Allocator(session,hostMemory);
        const auto& out=outputShapes.empty()?shapes:outputShapes;
        if(shapes.empty() || recurrentEnd>=shapes.size() || inputNames.size()!=shapes.size() || out.size()!=outputNames.size() ||
           (!outputPorts.empty() && outputPorts.size()!=out.size()))
            throw std::runtime_error("Mismatched device I/O layout");
        const auto count=[](const auto& shape){
            size_t size=1;for(auto n:shape)size*=static_cast<size_t>(n);return size;
        };
        for(const auto& shape:shapes)sizes.push_back(count(shape));
        outputSizes.resize(shapes.size());
        for(size_t i=0;i<out.size();++i){
            const auto port=outputPorts.empty()?i:outputPorts[i];
            const auto n=count(out[i]);
            if(port>=sizes.size() || n>sizes[port])
                throw std::runtime_error("Device output exceeds its state slot");
            outputSizes[port]=n;
        }
        // Keep recurrent states at the front of the packet, then history
        // producers, then read-only taps. One suffix upload updates the delay
        // lines, and one prefix download excludes all the input-only taps.
        offsets.resize(shapes.size());
        size_t total=0;
        const auto append=[&](size_t i){
            total=(total+63)&~size_t(63);
            offsets[i]=total;
            if(outputSizes[i])downloadElements=total+outputSizes[i];
            total+=sizes[i];
        };
        append(0);
        for(size_t i=1;i<shapes.size();++i)if(!hostUpdated(i-1))append(i);
        for(size_t i=1;i<shapes.size();++i)if(hostUpdated(i-1) && outputSizes[i])append(i);
        for(size_t i=1;i<shapes.size();++i)if(hostUpdated(i-1) && !outputSizes[i])append(i);
        // In the Wide graph the last three outputs shift the input queues
        // left by one frame, then append new data. SharedGraph mirrors
        // the queues on the host, so only the newest rows need to cross PCIe.
        if(previewFrames>1 && graphs && !manual){
            if(shapes.size()<4)throw std::runtime_error("Missing CUDA preview queues");
            for(size_t i=shapes.size()-3;i<shapes.size();++i){
                if(shapes[i].size()<2 || shapes[i][1]!=int64_t(previewFrames) || outputSizes[i]!=sizes[i])
                    throw std::runtime_error("Invalid CUDA preview queue");
                const auto n=sizes[i]/previewFrames;
                queues.push_back({i-1,sizes[i]-n,n,offsets[i]+sizes[i]-n});
                downloadElements=std::min(downloadElements,offsets[i]);
            }
        }
        elements=(total+63)&~size_t(63);const int64_t extent=static_cast<int64_t>(elements);
        for(int bank=0;bank<2;++bank){device[bank]=Ort::Value::CreateTensor<float>(gpuAllocator,&extent,1);host[bank]=Ort::Value::CreateTensor<float>(hostAllocator,&extent,1);}
        for(int bank=0;bank<2;++bank){bindings[bank]=Ort::IoBinding(session);
            bankOptions[bank].SetRunLogSeverityLevel(ORT_LOGGING_LEVEL_WARNING);
            if(driver->nativeStream())bankOptions[bank].AddConfigEntry("disable_synchronize_execution_providers","1");
            if(graphs && !manual)bankOptions[bank].AddConfigEntry("gpu_graph_id",std::to_string(graphBase+static_cast<uint64_t>(bank)).c_str());
            for(size_t i=0;i<shapes.size();++i){
                inputs[bank].push_back(Ort::Value::CreateTensor<float>(gpuMemory,gpu(bank)+offsets[i],sizes[i],shapes[i].data(),shapes[i].size()));
                bindings[bank].BindInput(inputNames[i].c_str(),inputs[bank].back());
            }
            // A history producer may emit one short code for several read taps.
            // Keep the entire transfer in the same pinned ping-pong allocation.
            for(size_t i=0;i<out.size();++i){
                const auto port=outputPorts.empty()?i:outputPorts[i];
                outputs[bank].push_back(Ort::Value::CreateTensor<float>(gpuMemory,gpu(1-bank)+offsets[port],outputSizes[port],out[i].data(),out[i].size()));
                bindings[bank].BindOutput(outputNames[i].c_str(),outputs[bank].back());
            }
        }
        completion=driver->makeCompletionEvent();
        reset();
    }
    ~CudaStateIo(){
        // Allocator buffers are released with the owning device context active.
        try {CudaTransfers::Scope scope(*driver);for(auto& executable:graphs)driver->destroyReplay(executable);for(auto& b:bindings)b=Ort::IoBinding{nullptr};for(auto& b:inputs)b.clear();for(auto& b:outputs)b.clear();
            for(auto& b:device)b=Ort::Value{nullptr};for(auto& b:host)b=Ort::Value{nullptr};driver->destroyEvent(completion);}catch(...){}
    }
    void reset(){for(int b=0;b<2;++b)std::fill_n(cpu(b),elements,0.f);dirtyFrom=0;}
    bool hostUpdated(size_t slot)const noexcept{return slot<recurrentBegin || slot>=recurrentEnd;}
    size_t outputSize(size_t slot)const noexcept{return outputSizes[slot+1];}
    struct Queue {size_t slot,retained,appended,offset;};
    const std::vector<Queue>& previewQueues()const noexcept{return queues;}
    const float* state(int bank,int slot)const{return cpu(bank)+offsets[static_cast<size_t>(slot)+1];}
    float* mutableState(int bank,int slot){
        const auto offset=offsets[static_cast<size_t>(slot)+1];
        dirtyFrom=std::min(dirtyFrom,offset);
        return cpu(bank)+offset;
    }
    void run(int bank,const float* spectrum,float* estimate){
        CudaTransfers::Scope scope(*driver);
        std::copy_n(spectrum,sizes[0],cpu(bank));
        auto submission = driver->lockSubmission();
        try {
            if(dirtyFrom<=((sizes[0]+63)&~size_t(63)))driver->upload(gpu(bank),cpu(bank),elements*sizeof(float));
            else {
                driver->upload(gpu(bank),cpu(bank),sizes[0]*sizeof(float));
                if(dirtyFrom<elements)
                    driver->upload(gpu(bank)+dirtyFrom,cpu(bank)+dirtyFrom,(elements-dirtyFrom)*sizeof(float));
            }
            dirtyFrom=elements;
            if(capture && driver->nativeStream()){
                if(!graphs[bank]){
                    // Warm lazy TRT allocations using the same input bank before capture.
                    session.Run(bankOptions[bank],bindings[bank]);driver->wait(completion);
                    driver->begin();void* graph=nullptr;
                    try{session.Run(bankOptions[bank],bindings[bank]);graph=driver->end();}
                    catch(...){driver->abortCapture();throw;}
                    graphs[bank]=driver->compileGraph(graph);
                }
                driver->replay(graphs[bank]);
            } else session.Run(bankOptions[bank],bindings[bank]);
            // The output packet includes the recurrent caches for CPU recovery and stereo forks.
            driver->download(cpu(1-bank),gpu(1-bank),downloadElements*sizeof(float));
            for(const auto& q:queues)
                driver->download(cpu(1-bank)+q.offset,gpu(1-bank)+q.offset,q.appended*sizeof(float));
            driver->recordCompletion(completion);
        }catch(...){dirtyFrom=0;try{driver->wait(completion);}catch(...){}throw;}

        // Keep each submission together, then let other instances enqueue while
        // this instance sleeps on the event recorded after its own output copy.
        if (submission.owns_lock()) submission.unlock();
        try {driver->synchronizeCompletion(completion);}
        catch (...) {dirtyFrom=0;throw;}
        std::copy_n(cpu(1-bank),sizes[0],estimate);
    }
private:
    Ort::Session& session;std::shared_ptr<CudaTransfers> driver;bool capture=false;uint64_t graphBase=0;
    Ort::MemoryInfo gpuMemory,hostMemory;Ort::Allocator gpuAllocator{nullptr},hostAllocator{nullptr};
    std::array<Ort::Value,2> device,host;
    const size_t recurrentBegin,recurrentEnd;
    std::vector<Queue> queues;
    std::vector<size_t> offsets,sizes,outputSizes;
    size_t elements=0,downloadElements=0,dirtyFrom=0;
    void* completion=nullptr;
    std::array<std::vector<Ort::Value>,2> inputs,outputs;
    std::array<Ort::IoBinding,2> bindings{Ort::IoBinding{nullptr},Ort::IoBinding{nullptr}};
    std::array<Ort::RunOptions,2> bankOptions;
    std::array<void*,2> graphs{};
    float* gpu(int bank){return device[bank].GetTensorMutableData<float>();}
    float* cpu(int bank){return host[bank].GetTensorMutableData<float>();}
    const float* cpu(int bank)const{return host[bank].GetTensorData<float>();}
};
}
#undef DEREVERB_CUDA_CALL
