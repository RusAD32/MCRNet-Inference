#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "MCRNetBackend.h"
#include "MCRNetHistory.h"
#include "CudaStateIo.h"
#include <cstdlib>
#include "GpuProfiling.h"
#include "OnnxRuntime.h"
#include "RealFFT.h"
#include "RoomLearning.h"
#include <onnxruntime_cxx_api.h>
#if !defined(__APPLE__)
#include <openvino/openvino.hpp>
#include "OpenVinoPool.h"
#include <openvino/op/constant.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/slice.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>
#include <map>
#include <mutex>
#include <semaphore>
#include <thread>
#include <tuple>
#include <atomic>
#include <limits>
#include <filesystem>
#if defined(__linux__) && defined(DEREVERB_LINUX_CUDA_ROOT)
#include <dlfcn.h>
#endif
#if defined(__APPLE__)
#include <sys/utsname.h>
#endif
#if defined(_WIN32)
#include "WindowsHost.h"
#endif

#ifndef DEREVERB_CUDA_CONCURRENT_RUNS
#define DEREVERB_CUDA_CONCURRENT_RUNS 1
#endif

#ifndef DEREVERB_CUDA_MEMORY_MB
#define DEREVERB_CUDA_MEMORY_MB 256
#endif

namespace dereverb {
namespace {
constexpr int maxWindow=3072, externalHop=512, maxBins=maxWindow/2+1, maxSlots=23, ringSize=8192;
constexpr int melLookaheadHops=8, melFineChannels=16, melBands=96;
#if defined(__linux__) && defined(DEREVERB_LINUX_CUDA_ROOT)
void loadLocalCudaRuntime()
{
    // Keep these driver dependencies loaded for the DAW process. Loading by
    // absolute path avoids changing its environment or global symbol lookup.
    static const auto libraries = [] {
        constexpr std::array filenames {
            "cuda_runtime/lib/libcudart.so.12",
            "cublas/lib/libcublasLt.so.12",
            "cublas/lib/libcublas.so.12",
            "curand/lib/libcurand.so.10",
            "cudnn/lib/libcudnn.so.9"
        };
        std::array<void*, filenames.size()> handles {};
        for (std::size_t i=0;i<filenames.size();++i)
        {
            const auto path=std::filesystem::path(DEREVERB_LINUX_CUDA_ROOT)/filenames[i];
            handles[i]=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
            if (!handles[i])
            {
                const std::string reason=dlerror();
                for (auto* handle : handles) if (handle) dlclose(handle);
                throw std::runtime_error("CUDA dependency could not load: "+reason);
            }
        }
        return handles;
    }();
    (void)libraries;
}
#endif
// An invalid estimate is a failed submission. Detect it while the input
// bank, preview queues and overlap-add state can still be retried on CPU.
void validateDeviceEstimate(std::span<const float> estimate) {
    for(float sample:estimate)
        if(!std::isfinite(sample))throw std::runtime_error("Nonfinite GPU spectrum");
}

// ORT retains captured addresses for the life of its session. All instances
// therefore use one fixed binding, always submitted from the same thread.
using StateBank = std::array<std::vector<float>,maxSlots>;
using StreamBanks = std::array<StateBank,2>;
// Copy a host preview queue into time order only at a device switch or fork.
void readQueue(const std::vector<float>& ring,size_t head,float* dst) {
    const auto split=ring.size()/melLookaheadHops*head;
    std::copy_n(ring.data()+split,ring.size()-split,dst);
    std::copy_n(ring.data(),split,dst+ring.size()-split);
}
class SharedGraph {
public:
    explicit SharedGraph(std::unique_ptr<CudaStateIo> workspace)
        : io(std::move(workspace)), worker([this]{ serve(); }) {}
    ~SharedGraph() { stopping=true; ready.release(); worker.join(); }

    // Wide keeps just one host mirror for each preview queue, in bank 0.
    // Materialize the chronological order only for a fork, switch or reset.
    bool queued(size_t slot) const noexcept {
        const auto& queues=io->previewQueues();
        return !queues.empty() && slot>=queues.front().slot;
    }
    // The session inference mutex serializes callers through completion.
    void run(uint64_t revision, StreamBanks& states, int active, size_t& head, int slots,
             const float* spectrum, std::span<float> estimate, LargeHistory* history) {
        // Large's delay lines are per stream. Read and write their rows
        // directly in the pinned workspace while we own the session lock.
        if(history)history->prepare([&](int i){return io->mutableState(bank,i);});
        // Consecutive hops from one stream already have its state on device.
        for(int i=0;i<slots;++i) {
            if(io->hostUpdated(i) ? history!=nullptr : lastRevision==revision)continue;
            auto* dst=io->mutableState(bank,i);
            if(queued(i))readQueue(states[0][i],head,dst);
            else std::copy(states[active][i].begin(),states[active][i].end(),dst);
        }
        lastRevision=0; // A failed submission cannot be reused.
        frame=spectrum;
        result=estimate.data();
        ready.release();
        done.acquire();
        if(error) std::rethrow_exception(error);
        validateDeviceEstimate(estimate);
        lastRevision=revision;
        bank^=1;
        if(history)history->advance(spectrum,[&](int i){return io->state(bank,i);});
        auto& output=states[1-active];
        const auto& queues=io->previewQueues();
        for(int i=0;i<slots-static_cast<int>(queues.size());++i) {
            if(history && io->hostUpdated(i))continue;
            if(const auto n=io->outputSize(i))std::copy_n(io->state(bank,i),n,output[i].data());
        }
        for(const auto& q:queues)
            std::copy_n(io->state(bank,int(q.slot))+q.retained,q.appended,states[0][q.slot].data()+q.appended*head);
        if(!queues.empty())head=(head+1)%melLookaheadHops;
    }
private:
    void serve() {
        for(;;) {
            ready.acquire();
            if(stopping) return;
            error=nullptr;
            try { io->run(bank,frame,result); }
            catch(...) { error=std::current_exception(); }
            done.release();
        }
    }
    std::unique_ptr<CudaStateIo> io;
    std::binary_semaphore ready{0},done{0};
    const float* frame=nullptr;
    float* result=nullptr;
    int bank=0;
    uint64_t lastRevision=0;
    bool stopping=false;
    std::exception_ptr error;
    std::thread worker;
};
struct Resources {
    std::mutex inferenceMutex;
    std::shared_ptr<const void> modelOwner;
    bool gpu=false;
    bool serializeGpu=true;
    bool resident=false;
    bool cudaGraph=false;
    bool singleRow=false;
    const void* modelIdentity=nullptr;
    std::size_t modelBytes=0;
#if ORT_API_VERSION < 24
    // Older vendor SDKs predate the graph assignment query.
    const char* expectedProvider="";
    std::atomic<bool> gpuNodesAssigned{false};
    static void ORT_API_CALL log(void* context,OrtLoggingLevel,const char*,const char*,const char*,const char* message) noexcept
    {
        auto* resource=static_cast<Resources*>(context);
        if(message && std::strstr(message,"placed on [") && std::strstr(message,resource->expectedProvider))
            resource->gpuNodesAssigned.store(true);
    }
#endif
    // Own the runtime lifetime together with its sessions on every platform.
    // CUDA must release its environment before process/driver exit handlers.
    Ort::Env env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_WARNING,"MCRNet");
    Resources() {env.DisableTelemetryEvents();}
    std::shared_ptr<CudaTransfers> transfers;
#if defined(_WIN32)
    ov::Core core;
#endif
    Ort::Allocator cudaHostAllocator{nullptr};
    Ort::Session ort{nullptr};
#if !defined(__APPLE__)
    ov::CompiledModel ovModel;
    std::unique_ptr<OpenVinoPool> pool;
#endif

    std::unique_ptr<SharedGraph> sharedGraph;
    ~Resources()
    {
        sharedGraph.reset();
        if (!cudaHostAllocator) return;
        try
        {
            // ORT can enqueue pinned-buffer release callbacks while destroying its
            // session. Retain the allocator until all those callbacks have run.
            CudaTransfers::Scope scope(*transfers);
            ort = Ort::Session{nullptr};
            transfers->drain();
            cudaHostAllocator = Ort::Allocator{nullptr};
        }
        catch (...) {} // Device loss may prevent a final stream synchronization.
    }
};
#if !defined(_WIN32)
#if !defined(__APPLE__)
ov::Core& ovCore() { static ov::Core core; return core; }
#endif
#endif
int previewSamples(SpectrumLayout layout, int modelHop) {
    return (layout==SpectrumLayout::largeJoint ? LargeHistory::preview :
            layout==SpectrumLayout::compactPreview ? 2 :
            melLookaheadHops)*modelHop;
}
class Backend final : public EnhancementBackend {
public:
    Backend(std::shared_ptr<Resources> shared, bool useOv, int internalHop, int hidden,
            std::string label, SilenceTail tail, SpectrumLayout layout,
            [[maybe_unused]] std::shared_ptr<CpuSharing> sharing={})
      : resources(std::move(shared)), openvino(useOv), modelHop(internalHop), name(std::move(label)),
        silenceTail(std::move(tail)), compact(layout==SpectrumLayout::compactPreview),
        large(layout==SpectrumLayout::largeJoint),
        lookahead(previewSamples(layout,modelHop)), n(maxWindow), bins(maxBins),
        slots(large?23:8), outputs(large?16:slots+1), left(n-modelHop), fft(n),
        description(mcrnetTiming(layout,modelHop)),
        memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault)) {
        description.name=name;
        if(compact) compactHistory=std::make_unique<CompactHistory>();
        if(large) largeHistory=std::make_unique<LargeHistory>();
        runOptions.SetRunLogSeverityLevel(ORT_LOGGING_LEVEL_WARNING);
        for(int i=0;i<n;++i) {
            window[i]=.5f-.5f*std::cos(2*std::numbers::pi*i/n);
            window[i]=std::sqrt(window[i]);
        }
        using Shape=std::vector<int64_t>;
        const int global=large?1024:compact?128:hidden==144?256:384;
        const int pending=compact || resources->singleRow?1:melLookaheadHops;
        const Shape spec{1,1,bins,2};
        std::vector<Shape> shapes{spec}, resultShapes;
        std::vector<size_t> ports;
        if(large) {
            // Slots 4..8 advance one hop. The other inputs are history reads.
            inNames={"frame","mic","fine","band","prior","unit","log","global","bh1","bh2"};
            shapes.insert(shapes.end(),{spec,{1,1,bins,16},{1,1,96,hidden},{1,1,96,128},
                                        spec,{1,1,bins},{1,1,global},{1,96,hidden},{1,96,hidden}});
            for(int i=0;i<14;++i) {
                inNames[10+i]="h"+std::to_string(i);
                shapes.push_back({1,1,96,128});
            }
            // Write the short context code into the first quarter of the
            // next prior buffer. Each decoder layer emits one new frame.
            ports={0,2,3,4,5,6,7,8,9,10,12,14,16,18,20,22};
            for(int i=0;i<outputs;++i) {
                outNames[i]="y"+std::to_string(i);
                resultShapes.push_back(i==3?Shape{1,1,96,32}:shapes[ports[i]]);
            }
        } else {
            inNames[0]="spectrum";outNames[0]="estimate";
            shapes.insert(shapes.end(),{spec,{1,1,bins},{1,1,global},{1,melBands,hidden},{1,melBands,hidden},
                                        {1,pending,bins,2},{1,pending,bins,melFineChannels},{1,pending,melBands,hidden}});
            resultShapes=shapes;
            for(int i=0;i<=slots;++i) {
                ports.push_back(i);
                if(i==0)continue;
                inNames[i]="cache_"+std::to_string(i-1);outNames[i]="next_"+std::to_string(i-1);
            }
        }
        const auto elements=[](const Shape& dims) {
            size_t count=1;
            for(auto d:dims)count*=size_t(d);
            return count;
        };
        for(int i=0;i<slots;++i) {
            const size_t size=elements(shapes[i+1]);
            // For a one-row graph bank 0 holds the complete ring. Bank 1
            // holds two fixed-address transfer rows, input then output.
            cache[0][i].resize(singleRow(i)?size*melLookaheadHops:size);
            cache[1][i].resize(singleRow(i)?size*2:size);
        }
        const auto inData=[&](int bank,int i){
            if(!i)return inputSpectrum.data();
            return cache[singleRow(i-1)?1:bank][i-1].data();
        };
        const auto outData=[&](int bank,int i){
            if(!i)return outputSpectrum.data();
            const auto slot=ports[i]-1;
            if(singleRow(slot))return cache[1][slot].data()+cache[1][slot].size()/2;
            return cache[1-bank][slot].data();
        };
#if !defined(__APPLE__)
        if(openvino) {
            // Retain only immutable port descriptors, never references to
            // constructor locals. The tensor storage lives in this channel.
            struct Port { std::string name; ov::Shape dims; float* data[2]; bool output; };
            std::vector<Port> desc;
            for(int i=0;i<=slots;++i)
                desc.push_back({inNames[i],ov::Shape(shapes[i].begin(),shapes[i].end()),{inData(0,i),inData(1,i)},false});
            for(int i=0;i<outputs;++i)
                desc.push_back({outNames[i],ov::Shape(resultShapes[i].begin(),resultShapes[i].end()),{outData(0,i),outData(1,i)},true});
            auto bind=[desc=std::move(desc),ins=shapes.size(),outs=resultShapes.size()](ov::CompiledModel& model) {
                if(model.inputs().size()!=ins || model.outputs().size()!=outs)
                    throw std::runtime_error("Unexpected OpenVINO model state count");
                std::array<ov::InferRequest,2> pair;
                for(int b=0;b<2;++b) {
                    pair[b]=model.create_infer_request();
                    for(const auto& port:desc) {
                        const auto value=port.output?model.output(port.name):model.input(port.name);
                        if(value.get_shape()!=port.dims || value.get_element_type()!=ov::element::f32)
                            throw std::runtime_error("OpenVINO tensor mismatch: "+port.name);
                        pair[b].set_tensor(port.name,ov::Tensor(ov::element::f32,port.dims,port.data[b]));
                    }
                }
                return pair;
            };
            if(resources->pool)
                pooled=std::make_unique<OpenVinoPool::Channel>(*resources->pool,std::move(sharing),std::move(bind));
            else requests=bind(resources->ovModel);
        } else
#endif
        {
            auto& session=resources->ort;
            if(session.GetInputCount()!=shapes.size() || session.GetOutputCount()!=resultShapes.size())
                throw std::runtime_error("Unexpected ORT model state count");
            Ort::AllocatorWithDefaultOptions allocator;
            const auto bind=[&](int i,bool output) {
                const auto& name=output?outNames[i]:inNames[i];
                const auto& shape=output?resultShapes[i]:shapes[i];
                auto actual=output?session.GetOutputNameAllocated(i,allocator):session.GetInputNameAllocated(i,allocator);
                auto type=output?session.GetOutputTypeInfo(i):session.GetInputTypeInfo(i);
                const auto info=type.GetTensorTypeAndShapeInfo();
                if(name!=actual.get() || info.GetShape()!=shape || info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("ORT tensor mismatch: "+name);
                (output?outPointers:inPointers).push_back(name.c_str());
                for(int b=0;b<2;++b) {
                    auto* data=output?outData(b,i):inData(b,i);
                    (output?ortOutputs:ortInputs)[b].push_back(Ort::Value::CreateTensor<float>(
                        memory,data,elements(shape),shape.data(),shape.size()));
                }
            };
            for(int i=0;i<=slots;++i)bind(i,false);
            for(int i=0;i<outputs;++i)bind(i,true);
            if(resources->resident && !resources->sharedGraph){
                cudaIo=std::make_unique<CudaStateIo>(session,resources->transfers,shapes,
                    std::vector<std::string>(inNames.begin(),inNames.begin()+slots+1),
                    std::vector<std::string>(outNames.begin(),outNames.begin()+outputs),
                    resources->cudaGraph,resultShapes,ports,
                    large?4:0,large || compact?5:slots,layout==SpectrumLayout::lookaheadMel?melLookaheadHops:0);
                if(resources->cudaGraph)
                    resources->sharedGraph=std::make_unique<SharedGraph>(std::move(cudaIo));
            }
        }
        reset();
    }
    const BackendInfo& info() const noexcept override {return description;}
    void reset() override {
        if(resources->sharedGraph) streamRevision=nextRevision.fetch_add(1,std::memory_order_relaxed);
        previewHead=0;
        for(auto& b:cache)for(auto& s:b)std::fill(s.begin(),s.end(),0.f);
        if(cudaIo)cudaIo->reset();
        if(compactHistory)compactHistory->reset();
        if(largeHistory)largeHistory->reset();
        inputRing.fill(0);sum.fill(0);weight.fill(0);received=0;nextFrame=0;nextOutput=0;bank=0;silentFrames=0;
    }
    bool copyStateFrom(const EnhancementBackend& source) override {
        if(&source==this)return true;
        auto* s=dynamic_cast<const Backend*>(&source);
        if(!s || n!=s->n || lookahead!=s->lookahead || slots!=s->slots || modelHop!=s->modelHop || cache[0][0].size()!=s->cache[0][0].size()
           || resources->modelIdentity!=s->resources->modelIdentity || resources->modelBytes!=s->resources->modelBytes) return false;
        if(resources->sharedGraph) streamRevision=nextRevision.fetch_add(1,std::memory_order_relaxed);
        previewHead=0;
        // Only the active bank is read. Inference overwrites the other bank.
        const int b=s->bank;
        for(int i=0;i<slots;++i){
            // LargeHistory::prepare reconstructs every other input before
            // inference. Only the five recurrent states survive verbatim.
            if(large && (i<4 || i>8))continue;
            const auto dstBank=queued(i)?0:b;
            auto* dst=cudaIo?cudaIo->mutableState(b,i):cache[dstBank][i].data();
            if(s->queued(i))
                readQueue(s->cache[0][i],s->previewHead,dst);
            else {
                const auto* from=s->cudaIo?s->cudaIo->state(b,i):s->cache[b][i].data();
                std::copy_n(from,cache[0][i].size(),dst);
            }
        }
        if(compactHistory)*compactHistory=*s->compactHistory;
        if(largeHistory)largeHistory->copyFrom(*s->largeHistory);
        inputRing=s->inputRing;sum=s->sum;weight=s->weight;received=s->received;nextFrame=s->nextFrame;
        nextOutput=s->nextOutput;bank=s->bank;silentFrames=s->silentFrames;return true;
    }
    bool canRetryFailedHop() const noexcept override {
        // A/B/C have a single inference and a small active input bank. Keep
        // Large's checkpoint incremental to avoid copying 55 MiB on dropout.
        return !large && modelHop==externalHop;
    }
    void processHop(const float* input,float* output) override {
        processRoomHop(input,output,nullptr);
    }
    void processRoomHop(const float* input,float* output,RoomLearning* room) override {
        for(int j=0;j<externalHop;++j)inputRing[(received+j)%ringSize]=input[j];
        // Publish the input position only after successful inference. On
        // retry the same input overwrites the same uncommitted ring samples.
        const auto end=received+externalHop;
        while(nextFrame+n-left<=end) { runFrame(nextFrame,room);nextFrame+=modelHop; }
        received=end;
        if(received<=description.intrinsicLatency) {std::fill_n(output,externalHop,0.f);return;}
        for(int j=0;j<externalHop;++j) {
            auto pos=nextOutput+j;auto index=pos%ringSize;
            output[j]=weight[index]>1e-12f ? sum[index]/weight[index] : 0.f;
            if(!std::isfinite(output[j]))throw std::runtime_error("Nonfinite MCRNet output");
            sum[index]=weight[index]=0;
        }
        nextOutput+=externalHop;
    }
private:
    bool singleRow(size_t i) const noexcept {return resources->singleRow && i>=5;}
    bool queued(size_t i) const noexcept {
        return singleRow(i) || (resources->sharedGraph && resources->sharedGraph->queued(i));
    }
    // Read the oldest row before inference. Commit its replacement only
    // after a valid estimate, so a failed submission is still CPU-retryable.
    void transferPreview(bool commit) noexcept {
        for(int i=5;i<8;++i) {
            const auto stride=cache[1][i].size()/2;
            auto* row=cache[0][i].data()+previewHead*stride;
            auto* io=cache[1][i].data();
            if(commit)std::copy_n(io+stride,stride,row);
            else std::copy_n(row,stride,io);
        }
        if(commit)previewHead=(previewHead+1)%melLookaheadHops;
    }
    void runFrame(int64_t center,RoomLearning* room) {
        const int bands=large?7:3;
        if(room && !room->acceptsBandSize(cache[bank][bands].size()))
            throw std::runtime_error("Room profile size does not match the selected MCRNet");
        const auto write=[&](int i){return cudaIo?cudaIo->mutableState(bank,i):cache[bank][i].data();};
        const auto read=[&](int i)->const float* {return cudaIo?cudaIo->state(bank,i):cache[bank][i].data();};
        if(room && (room->clearBands() || room->initialBand(0))) {
            // Only the two band GRUs encode the memory being discarded.
            // Preserve global state, spectrum queues and overlap-add timing.
            for(int i : {bands,bands+1}) {
                auto* state=write(i);
                if(const auto* seed=room->initialBand(i-bands))
                    std::copy_n(seed,cache[bank][i].size(),state);
                else std::fill_n(state,cache[bank][i].size(),0.f);
            }
            if(resources->sharedGraph) streamRevision=nextRevision.fetch_add(1,std::memory_order_relaxed);
        }
        bool zero=true;
        { DEREVERB_PROFILE_SCOPE(window);
        for(int i=0;i<n;++i) {
            auto source=center+i-left;
            auto sample=source<0?0.f:inputRing[source%ringSize];
            zero=zero && sample==0;
            time[i]=sample*window[i];
        }
        }
        const auto nextSilentFrames=zero?silentFrames+1:0;
        auto ms=silenceTail?std::max(0,silenceTail()):0;
        auto tailFrames=(static_cast<int64_t>(ms)*48000+1000*modelHop-1)/(1000*modelHop);
        if(zero && tailFrames>0 && nextSilentFrames>tailFrames+lookahead/modelHop) {
            silentFrames=nextSilentFrames;
            if(room)room->processFrame(nullptr,nullptr,window.data(),fft);
            return;
        }
        {DEREVERB_PROFILE_SCOPE(fftForward);fft.forward(time.data(),spectrum.data());}
        {DEREVERB_PROFILE_SCOPE(pack);
        for(int i=0;i<bins;++i){inputSpectrum[2*i]=spectrum[i].r;inputSpectrum[2*i+1]=spectrum[i].i;}}
        auto* graph=resources->sharedGraph.get();
        if(largeHistory && !graph)largeHistory->prepare(write);
        if(resources->singleRow)transferPreview(false);
#if !defined(__APPLE__)
        if(openvino) {
            if(pooled) pooled->infer(bank);
            else requests[bank].infer();
        } else
#endif
        {
            // CUDA uses independent per-thread execution contexts. Serializing
            // it here caused multi-instance deadline misses. DirectML requires
            // serialization; other providers retain the conservative guard.
            std::unique_lock lock(resources->inferenceMutex,std::defer_lock);
            {DEREVERB_PROFILE_SCOPE(mutexWait);if(resources->gpu && resources->serializeGpu)lock.lock();}
            DEREVERB_PROFILE_SCOPE(ortRun);
            if(graph)graph->run(streamRevision,cache,bank,previewHead,slots,inputSpectrum.data(),
                {outputSpectrum.data(),size_t(2*bins)},largeHistory.get());
            else if(cudaIo)cudaIo->run(bank,inputSpectrum.data(),outputSpectrum.data());
            else resources->ort.Run(runOptions,inPointers.data(),ortInputs[bank].data(),slots+1,
                                   outPointers.data(),ortOutputs[bank].data(),outputs);
        }
        if(resources->gpu && !graph)validateDeviceEstimate({outputSpectrum.data(),size_t(2*bins)});
        silentFrames=nextSilentFrames;
        bank^=1;
        if(resources->singleRow)transferPreview(true);
        if(compactHistory)compactHistory->advance(write);
        if(largeHistory && !graph)largeHistory->advance(inputSpectrum.data(),read);
        if(room && room->captureDue())room->captureBands(read(bands),read(bands+1));
        if(center<lookahead) {
            if(room)room->processFrame(inputSpectrum.data(),nullptr,window.data(),fft);
            return;
        }
        {DEREVERB_PROFILE_SCOPE(unpack);
        for(int i=0;i<bins;++i){spectrum[i].r=outputSpectrum[2*i];spectrum[i].i=outputSpectrum[2*i+1];}}
        if(room)room->processFrame(inputSpectrum.data(),spectrum.data(),window.data(),fft);
        {DEREVERB_PROFILE_SCOPE(fftInverse);fft.inverse(spectrum.data(),time.data());}
        DEREVERB_PROFILE_SCOPE(overlapAdd);
        for(int i=0;i<n;++i) {
            auto position=center-lookahead+i-left;
            if(position<0)continue;
            auto index=position%ringSize;
            sum[index]+=time[i]*window[i]/n;weight[index]+=window[i]*window[i];
        }
    }
    std::shared_ptr<Resources> resources;bool openvino;int modelHop;std::string name;SilenceTail silenceTail;
    const bool compact,large;
    const int lookahead,n,bins,slots,outputs,left;
    std::unique_ptr<CompactHistory> compactHistory;
    std::unique_ptr<LargeHistory> largeHistory;
    RealFFT fft;BackendInfo description;Ort::MemoryInfo memory;
    Ort::RunOptions runOptions;
#if !defined(__APPLE__)
    std::array<ov::InferRequest,2> requests;
#endif
    std::array<float,maxWindow> window{},time{};std::array<RealFFT::Complex,maxBins> spectrum{};
    std::array<float,maxBins*2> inputSpectrum{},outputSpectrum{};
    std::array<float,ringSize> inputRing{},sum{},weight{};
    StreamBanks cache;
    size_t previewHead=0;
    std::array<std::vector<Ort::Value>,2> ortInputs,ortOutputs;
    std::array<std::string,maxSlots+1> inNames,outNames;
    std::vector<const char*> inPointers,outPointers;
    int64_t received=0,nextFrame=0,nextOutput=0,silentFrames=0;int bank=0;
    inline static std::atomic<uint64_t> nextRevision{1};
    uint64_t streamRevision=0;
    std::unique_ptr<CudaStateIo> cudaIo;
#if !defined(__APPLE__)
    // Unregister before destroying buffers referenced by the request banks.
    std::unique_ptr<OpenVinoPool::Channel> pooled;
#endif
};
}
BackendInfo mcrnetTiming(SpectrumLayout layout,int modelHop) {
    const bool compact=layout==SpectrumLayout::compactPreview;
    const bool large=layout==SpectrumLayout::largeJoint;
    const auto preview=previewSamples(layout,modelHop);
    // Compact uses the two synthesis hops already budgeted in Fast.
    // Large emits its first complete hop as soon as all six windows exist.
    BackendInfo info{"",48000,externalHop,(compact || large ? 5 : 7)*externalHop+preview,4*externalHop,2*externalHop};
    info.handlesSilenceInternally=true;
    if(preview && !compact) info.resamplingPhaseReference=11*externalHop;
    return info;
}
#if !defined(__APPLE__)
// OpenVINO 2026.4 merges adjacent cache slices into a VariadicSplit.
// Its GPU ReduceFCDimensions pass then asks that multi-output node for
// a default output and throws. Use the equivalent single-index Gather
// for the oldest frame so this projection keeps a single-output input.
static void gatherProjectionFrame(const std::shared_ptr<ov::Model>& graph)
{
    using namespace ov::op;
    for(const auto& op:graph->get_ordered_ops())
    {
        const auto mm=ov::as_type_ptr<v0::MatMul>(op);
        if(!mm)continue;
        const auto slice=ov::as_type_ptr<v8::Slice>(mm->input_value(0).get_node_shared_ptr());
        if(!slice || slice->get_input_size()!=5)continue;
        const auto isScalar=[&](size_t i,int64_t value){
            const auto c=ov::as_type_ptr<v0::Constant>(slice->input_value(i).get_node_shared_ptr());
            return c && c->get_shape()==ov::Shape{1} && c->cast_vector<int64_t>()[0]==value;
        };
        if(!isScalar(1,0) || !isScalar(2,1) || !isScalar(3,1) || !isScalar(4,1))continue;
        auto frame=std::make_shared<v8::Gather>(slice->input_value(0),slice->input_value(1),slice->input_value(4));
        slice->output(0).replace(frame->output(0));
    }
}
#endif

BackendFactory makeMCRNetFactory(const void* data,std::size_t bytes,bool openvino,
                                      const char* label,int modelHop,int hidden,int threads,SilenceTail tail,GpuProvider gpu,std::shared_ptr<const void> owner,MCRNetGpuOptions gpuOptions,SpectrumLayout layout,std::shared_ptr<CpuSharing> sharing) {
    if(threads==0)threads=defaultInferenceThreads();
    if(threads<1)throw std::runtime_error("Invalid MCRNet thread count");
#if defined(__APPLE__)
    if(openvino || gpu==GpuProvider::openVino)
        throw std::runtime_error("OpenVINO is not compiled into this build");
#elif defined(_WIN32)
    if(gpu==GpuProvider::openVino && isRunningUnderWine())
        throw std::runtime_error("OpenVINO GPU is unavailable under Wine");
#endif
    if(gpu!=GpuProvider::none)openvino=gpu==GpuProvider::openVino;
    if(gpu!=GpuProvider::none)sharing.reset();
    // Embedded model identity + configuration. Weak entries release VRAM when
    // the last instance is destroyed. Stream buffers never enter this cache.
    using Key=std::tuple<const void*,std::size_t,int,int,bool,bool,bool,std::string,std::string,bool,SpectrumLayout,int,int,PreviewDimensions>;
    static std::mutex gpuMutex,cpuMutex;
    static std::map<Key,std::weak_ptr<Resources>> gpuCache,cpuCache;
    auto& cacheMutex=sharing?cpuMutex:gpuMutex;
    auto& cache=sharing?cpuCache:gpuCache;
    std::unique_lock cacheLock(cacheMutex,std::defer_lock);
    std::shared_ptr<Resources> resources;
    const bool cudaBlockingWait = gpu==GpuProvider::cuda && gpuOptions.residentState
        && gpuOptions.cudaBlockingWait;
    const Key key{data,bytes,threads,static_cast<int>(gpu),gpuOptions.residentState,
                  gpuOptions.cudaGraph,cudaBlockingWait,gpuOptions.engineCachePath,gpuOptions.cachePrefix,
                  openvino,layout,modelHop,hidden,gpuOptions.previewDimensions};
    // A graph session serializes inference. Give each playback backend its own
    // submission stream so independent stereo tracks can overlap on the GPU.
    const bool shareSession=sharing || (gpu!=GpuProvider::none && !(gpu==GpuProvider::cuda && gpuOptions.cudaGraph) && (gpu!=GpuProvider::coreML || gpuOptions.shareCoreMLSession));
    if(shareSession) {
        cacheLock.lock();
        for(auto i=cache.begin();i!=cache.end();)if(i->second.expired())i=cache.erase(i);else ++i;
        resources=cache[key].lock();
    } else if(gpu==GpuProvider::coreML || (gpu==GpuProvider::cuda && gpuOptions.cudaGraph)) {
        // Private prediction models still reuse one converted asset path.
        // Serialize setup so simultaneous instance activation cannot read a
        // partially written CoreML package. Steady-state Run takes no such lock.
        cacheLock.lock();
    }
    if(!resources) {
    resources=std::make_shared<Resources>();resources->gpu=gpu!=GpuProvider::none;
    resources->cudaGraph=gpu==GpuProvider::cuda && gpuOptions.cudaGraph;
    // CoreML protects each native model's Predict/output-copy operation inside
    // ORT. A second whole-Run lock prevents independent partitions from pipelining.
    resources->serializeGpu=gpu==GpuProvider::coreML?false:
        gpu!=GpuProvider::cuda || !DEREVERB_CUDA_CONCURRENT_RUNS || resources->cudaGraph;
    if(resources->cudaGraph && !gpuOptions.residentState)throw std::runtime_error("CUDA Graphs require resident device I/O");
    resources->modelOwner=std::move(owner);
    resources->modelIdentity=data;resources->modelBytes=bytes;
    resources->resident=gpuOptions.residentState && gpu==GpuProvider::cuda;
    if(resources->resident)resources->transfers=std::make_shared<CudaTransfers>(cudaBlockingWait);
    std::vector<char> deviceModel;
    const auto* graphBytes=static_cast<const char*>(data);
    if(gpuOptions.previewDimensions.front()) {
        if(layout!=SpectrumLayout::lookaheadMel || resources->resident || sharing)
            throw std::invalid_argument("Single-row preview requires a Wide model with host I/O");
        // Only the six verified sequence dimensions differ. Never edit
        // embedded bytes or use this transient buffer as the cache key.
        deviceModel.assign(graphBytes,graphBytes+bytes);
        for(const auto offset:gpuOptions.previewDimensions) {
            // TensorShapeProto.Dimension { dim_value: 8 } (a two-byte submessage).
            if(offset<3 || offset>=bytes || deviceModel[offset-3]!=0x0a ||
               deviceModel[offset-2]!=2 || deviceModel[offset-1]!=8 || deviceModel[offset]!=melLookaheadHops)
                throw std::invalid_argument("Mismatched Wide preview dimensions");
            deviceModel[offset]=1;
        }
        graphBytes=deviceModel.data();
        resources->singleRow=true;
    }
#if !defined(__APPLE__)
    if(openvino) {
#if defined(_WIN32)
        auto& core=resources->core;
#else
        auto& core=ovCore();
#endif
        auto read=[&core,graphBytes,bytes] { return core.read_model(std::string(graphBytes,bytes),ov::Tensor{}); };
        if(gpu==GpuProvider::openVino)
        {
            auto graph=read();
            gatherProjectionFrame(graph);
            resources->ovModel=core.compile_model(graph,"GPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                ov::num_streams(1),ov::hint::inference_precision(ov::element::f32));
        }
        else {
            auto build=[&core,read,threads](int streams) {
                return core.compile_model(read(),"CPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                    ov::num_streams(streams),ov::inference_num_threads(threads*streams),
                    ov::hint::inference_precision(ov::element::f32),ov::hint::enable_cpu_pinning(false));
            };
            resources->ovModel=build(1);
            if(sharing) {
                const int limit=std::max(1,int(std::thread::hardware_concurrency())/threads);
                resources->pool=std::make_unique<OpenVinoPool>(resources->ovModel,limit,std::move(build));
            }
        }
    } else
#endif
    {
        Ort::SessionOptions options;options.SetIntraOpNumThreads(threads);options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.AddConfigEntry("session.intra_op.allow_spinning","0");options.AddConfigEntry("session.inter_op.allow_spinning","0");
        const char* expectedProvider=nullptr;
        if(gpu!=GpuProvider::none) {
            expectedProvider=gpu==GpuProvider::cuda?"CUDAExecutionProvider":
                gpu==GpuProvider::directML?"DmlExecutionProvider":gpu==GpuProvider::migraphX?
                "MIGraphXExecutionProvider":"CoreMLExecutionProvider";
#if ORT_API_VERSION >= 24
            options.AddConfigEntry("session.record_ep_graph_assignment_info","1");
#else
            resources->expectedProvider=expectedProvider;
            options.SetLogSeverityLevel(0);
            Ort::ThrowOnError(Ort::GetApi().SetSessionLogVerbosityLevel(options,1));
            Ort::ThrowOnError(Ort::GetApi().SetUserLoggingFunction(options,&Resources::log,resources.get()));
#endif
            if(gpu==GpuProvider::cuda) {
#if defined(__linux__) && defined(DEREVERB_LINUX_CUDA_ROOT)
                loadLocalCudaRuntime();
#endif
                Ort::CUDAProviderOptions cuda;
                cuda.Update({{"device_id","0"},{"gpu_mem_limit",std::to_string(
                    static_cast<size_t>(DEREVERB_CUDA_MEMORY_MB)*1024*1024)},
                    {"arena_extend_strategy","kSameAsRequested"},{"cudnn_conv_algo_search","HEURISTIC"},
                    {"cudnn_conv_use_max_workspace","0"},{"do_copy_in_default_stream","1"},{"use_tf32","0"},
                    {"enable_cuda_graph",resources->cudaGraph && gpu==GpuProvider::cuda?"1":"0"}});
                if(resources->transfers && resources->transfers->nativeStream())cuda.UpdateWithValue("user_compute_stream",resources->transfers->nativeStream());
                options.AppendExecutionProvider_CUDA_V2(*cuda);
            } else if(gpu==GpuProvider::coreML) {
                std::unordered_map<std::string,std::string> settings{{"MLComputeUnits","CPUAndGPU"},
                    {"ModelFormat","MLProgram"},{"RequireStaticInputShapes","1"},{"AllowLowPrecisionAccumulationOnGPU","0"}};
#if defined(__APPLE__)
                if(!gpuOptions.engineCachePath.empty() && !gpuOptions.cachePrefix.empty()){
                    utsname system{};
                    if(uname(&system)!=0)throw std::runtime_error("Cannot identify CoreML cache platform");
                    const auto scope="ort-"+std::string(OrtGetApiBase()->GetVersionString())+"-coreml-"+
                        system.machine+"-"+system.release+"-cpuandgpu-f32acc"+(resources->singleRow?"-preview1":"");
                    const auto path=std::filesystem::u8path(gpuOptions.engineCachePath)/scope/gpuOptions.cachePrefix;
                    std::filesystem::create_directories(path);
                    settings["ModelCacheDirectory"]=path.string();
                }
#endif
                options.AppendExecutionProvider("CoreML",settings);
            } else if(gpu==GpuProvider::migraphX) {
                OrtMIGraphXProviderOptions migraph{};migraph.device_id=0;
                migraph.migraphx_mem_limit=std::numeric_limits<size_t>::max();
                options.AppendExecutionProvider_MIGraphX(migraph);
            } else if(gpu==GpuProvider::directML) {
#if defined(_WIN32)
                options.DisableMemPattern();options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                HMODULE runtime=nullptr;
                GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    reinterpret_cast<LPCWSTR>(OrtGetApiBase()->GetApi),&runtime);
                using Append=OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*,int);
                auto append=reinterpret_cast<Append>(GetProcAddress(runtime,"OrtSessionOptionsAppendExecutionProvider_DML"));
                if(!append)throw std::runtime_error("ONNX Runtime does not export the DirectML provider");
                const int adapter=directMLAdapterIndex();
                if(adapter<0)throw std::runtime_error("No hardware DirectX 12 adapter available");
                Ort::ThrowOnError(append(options,adapter));
#else
                throw std::runtime_error("DirectML requires Windows");
#endif
            }
        }
        resources->ort=Ort::Session(resources->env,graphBytes,bytes,options);
        // Registration alone is insufficient. ORT can place the entire
        // network on CPU. Permit a partitioned model, but reject zero work.
        if(expectedProvider) {
#if ORT_API_VERSION >= 24
            const auto partitions=resources->ort.GetEpGraphAssignmentInfo();
            const bool assigned=std::any_of(partitions.begin(),partitions.end(),[&](const auto& p) {
                return p.GetEpName()==expectedProvider && !p.GetNodes().empty();
            });
#else
            const bool assigned=resources->gpuNodesAssigned.load();
#endif
            if(!assigned)throw std::runtime_error(std::string("No model nodes were assigned to ")+expectedProvider);
        }
        if (resources->transfers && resources->transfers->nativeStream())
            resources->cudaHostAllocator = Ort::Allocator(resources->ort,
                Ort::MemoryInfo("CudaPinned",OrtDeviceAllocator,0,OrtMemTypeCPUOutput));
    }
    if(gpu!=GpuProvider::none && (gpu!=GpuProvider::openVino || resources->singleRow)) {
        // Exercise device execution before publishing this shared session.
        auto probe=std::make_unique<Backend>(resources,openvino,modelHop,hidden,label,SilenceTail{},layout);
        std::array<float,externalHop> input{},output{};input.fill(.001f);
        for(int i=0;i<12;++i)probe->processHop(input.data(),output.data());
    }
    if(shareSession)cache[key]=resources;
    }
    if(sharing)sharing->session=resources;
    auto backendLabel = std::string(label);
    if (resources->singleRow) backendLabel += " - single-row preview";
    if (resources->sharedGraph) backendLabel += " - CUDA graph";
    if (cudaBlockingWait) backendLabel += " - blocking waits";
    return [resources,sharing,openvino,modelHop,hidden,layout,label=std::move(backendLabel),tail=std::move(tail)] {
        return std::make_unique<Backend>(resources,openvino,modelHop,hidden,label,tail,layout,sharing);
    };
}
}
