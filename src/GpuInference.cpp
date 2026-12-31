#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "GpuInference.h"
#include "GpuProfiling.h"
#include "OnnxRuntime.h"
#include <algorithm>
#include <semaphore>
#include <stdexcept>
#if !defined(__APPLE__)
#include <openvino/openvino.hpp>
#endif
#if defined(_WIN32)
#include "WindowsHost.h"
#include <dxgi1_2.h>
#include <d3d12.h>
#else
#include <dlfcn.h>
#endif

namespace dereverb
{
namespace
{
#if !defined(__APPLE__)
bool hasCudaDevice()
{
#if defined(_WIN32)
    auto library=LoadLibraryW(L"nvcuda.dll");
    if(!library)return false;
    auto init=reinterpret_cast<int(WINAPI*)(unsigned)>(GetProcAddress(library,"cuInit"));
    auto count=reinterpret_cast<int(WINAPI*)(int*)>(GetProcAddress(library,"cuDeviceGetCount"));
#else
    auto library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    if(!library)return false;
    auto init=reinterpret_cast<int(*)(unsigned)>(dlsym(library,"cuInit"));
    auto count=reinterpret_cast<int(*)(int*)>(dlsym(library,"cuDeviceGetCount"));
#endif
    int devices=0;
    // Driver enumeration only; no CUDA context, allocation or kernels.
    const bool found=init && count && init(0)==0 && count(&devices)==0 && devices>0;
#if defined(_WIN32)
    FreeLibrary(library);
#else
    dlclose(library);
#endif
    return found;
}
#endif
}
#if defined(_WIN32)
namespace
{
constexpr bool hardwareAdapter(UINT vendor, UINT device, UINT flags) noexcept
{
    // The Basic Render Driver can also own the primary display. In that
    // case DXGI can list it twice, once without the software flag.
    // https://learn.microsoft.com/windows/win32/direct3ddxgi/d3d10-graphics-programming-guide-dxgi
    return !(flags & DXGI_ADAPTER_FLAG_SOFTWARE) && !(vendor == 0x1414 && device == 0x008c);
}
static_assert(!hardwareAdapter(0x1414, 0x008c, 0));
static_assert(!hardwareAdapter(0, 0, DXGI_ADAPTER_FLAG_SOFTWARE));
static_assert(hardwareAdapter(0x1002, 0x008c, 0));
}

int directMLAdapterIndex() noexcept
{
    // ORT expects the original DXGI ordinal, including skipped adapters.
    // Probe with a null output so discovery does not create a device.
    const auto library=LoadLibraryExW(L"d3d12.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!library)return -1;
    const auto probe=reinterpret_cast<decltype(&D3D12CreateDevice)>(GetProcAddress(library,"D3D12CreateDevice"));
    IDXGIFactory1* factory=nullptr;
    int found=-1;
    if(probe && SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
    {
        for(UINT index=0;found<0;++index)
        {
            IDXGIAdapter1* adapter=nullptr;
            if(factory->EnumAdapters1(index,&adapter)!=S_OK)break;
            DXGI_ADAPTER_DESC1 description{};
            if(SUCCEEDED(adapter->GetDesc1(&description)) &&
                hardwareAdapter(description.VendorId,description.DeviceId,description.Flags)
                && SUCCEEDED(probe(adapter,D3D_FEATURE_LEVEL_11_0,__uuidof(ID3D12Device),nullptr)))
                found=static_cast<int>(index);
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(library);
    return found;
}
#endif
GpuProvider availableGpuProvider() noexcept
{
    try
    {
        // Also initializes ORT's API in delay-loaded Windows builds.
        auto env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_ERROR,"MCRNetGpuDiscovery");
        env.DisableTelemetryEvents();
        const auto providers=Ort::GetAvailableProviders();
        auto has=[&](const char* name){return std::find(providers.begin(),providers.end(),name)!=providers.end();};
#if !defined(__APPLE__)
        if(has("CUDAExecutionProvider") && hasCudaDevice()){
            return GpuProvider::cuda;
        }
#endif
#if defined(_WIN32)
        if(has("DmlExecutionProvider") && directMLAdapterIndex()>=0)return GpuProvider::directML;
#elif defined(__APPLE__)
        if(has("CoreMLExecutionProvider"))return GpuProvider::coreML;
#endif
#if defined(__linux__)
        if(has("MIGraphXExecutionProvider"))
        {
            auto library=dlopen("libamdhip64.so",RTLD_NOW|RTLD_LOCAL);
            if(library)
            {
                auto count=reinterpret_cast<int(*)(int*)>(dlsym(library,"hipGetDeviceCount"));
                int devices=0;const bool found=count && count(&devices)==0 && devices>0;
                dlclose(library);if(found)return GpuProvider::migraphX;
            }
        }
#endif
#if !defined(__APPLE__)
 #if defined(_WIN32)
        // Wine can enumerate an OpenVINO GPU even though its OpenCL bridge
        // aborts the host in clCreateCommandQueueWithProperties. CUDA and
        // DirectML have their own discovery above and do not use that bridge.
        if (isRunningUnderWine()) return GpuProvider::none;
 #endif
        ov::Core core;
        for(const auto& device:core.get_available_devices())
            if(device=="GPU" || device.rfind("GPU.",0)==0)return GpuProvider::openVino;
#endif
    }
    catch(...) {}
    return GpuProvider::none;
}
const char* gpuProviderName(GpuProvider p) noexcept
{
    switch(p) {case GpuProvider::cuda:return "CUDA";case GpuProvider::directML:return "DirectML";
        case GpuProvider::coreML:return "CoreML";case GpuProvider::migraphX:return "MIGraphX";
        case GpuProvider::openVino:return "OpenVINO GPU";default:return "CPU";}
}
struct GpuController::Slot
{
    explicit Slot(BackendFactory f):factory(std::move(f)){}
    BackendFactory factory;
    std::unique_ptr<EnhancementBackend> backend;
    std::atomic<int> state{0}; // pending, loading, ready, failed
    EnhancementBackend::HopTask task=nullptr;
    void* context=nullptr;
    std::binary_semaphore finished{0};
};
GpuController::GpuController(GpuProvider p):provider(p){}
GpuController::~GpuController()
{
    {const std::lock_guard lock(mutex);stopping=true;}
    wake.notify_one();if(loader.joinable())loader.join();
}
void GpuController::setEnabled(bool enabled)
{
    {const std::lock_guard lock(mutex);
        if(enabled && provider==GpuProvider::none)return;
        if(failed.exchange(false))
            for(auto& weak:slots)if(auto slot=weak.lock())if(slot->state.load()==3)slot->state.store(0);
        requested.store(enabled);error.clear();
        if(enabled && !loader.joinable())
        {
            try {loader=std::thread([this]{run();});}
            catch(const std::exception& e){requested.store(false);failed.store(true);error=e.what();}
        }
    }
    wake.notify_one();
}
std::shared_ptr<GpuController::Slot> GpuController::add(BackendFactory factory)
{
    auto slot=std::make_shared<Slot>(std::move(factory));
    {const std::lock_guard lock(mutex);
        slots.erase(std::remove_if(slots.begin(),slots.end(),[](auto& s){return s.expired();}),slots.end());
        slots.push_back(slot);}
    wake.notify_one();return slot;
}
GpuController::Route GpuController::route() const noexcept
{
    if(!requested.load())return failed.load() ? Route::fallback : Route::cpu;
    const std::lock_guard lock(mutex);
    if(failed.load())return Route::fallback;
    if(!requested.load())return Route::cpu;
    // A request alone doesn't imply a device model exists. Each live
    // stream must have completed the loader's device warm-up.
    auto result=Route::cpu;
    for(const auto& weak:slots)if(auto slot=weak.lock())
    {
        const auto state=slot->state.load();
        if(state==3)return Route::fallback;
        if(state<2)return Route::loading;
        result=Route::gpu;
    }
    return result;
}
std::string GpuController::status() const
{
    const std::lock_guard lock(mutex);
    if(failed.load())return "GPU unavailable: "+error+". CPU processing continues.";
    if(requested.load()){
        std::string initialized;
        for(const auto& weak:slots)if(auto slot=weak.lock())if(slot->state.load()==2){
            const auto& name=slot->backend->info().name;
            if(initialized.find(name)==std::string::npos){if(!initialized.empty())initialized+="; ";initialized+=name;}
        }
        if(!initialized.empty())return initialized;
    }
    return std::string(gpuProviderName(provider))+(requested.load()?" requested":" available; click to enable");
}
void GpuController::fail(const std::string& message)
{
    const std::lock_guard lock(mutex);
    if(!requested.load())return; // e.g. a failed last hop while fading back to CPU
    error=message;requested.store(false);failed.store(true);
}
bool GpuController::trySubmit(const std::shared_ptr<Slot>& slot, EnhancementBackend::HopTask task, void* context) noexcept
{
    // Reuse the idle loader. Never queue audio behind compilation or
    // wait for another thread to release the controller lock.
    if(!requested.load() || slot->state.load()!=2)return false;
    std::unique_lock lock(mutex,std::try_to_lock);
    if(!lock || !idle || submitted || stopping)return false;
    slot->task=task;
    slot->context=context;
    submitted=slot;
    wake.notify_one();
    return true;
}
void GpuController::run()
{
    std::unique_lock lock(mutex);
    while(!stopping)
    {
        if(submitted)
        {
            auto job=std::move(submitted);
            lock.unlock();
            job->task(job->context);
            job->context=nullptr;
            job->finished.release();
            lock.lock();
            continue;
        }
        std::shared_ptr<Slot> pending;
        if(requested.load())for(auto& weak:slots)if(auto slot=weak.lock())
            if(slot->state.load()==0){pending=std::move(slot);break;}
        if(!pending){idle=true;wake.wait(lock);idle=false;continue;}
        pending->state.store(1);lock.unlock();
        auto loadFailed=[&](const char* reason)
        {
            // Compilation can outlive the stream that requested it. Release
            // our reference first so an old model cannot disable its successor.
            std::weak_ptr<Slot> target=pending;
            pending.reset();
            const std::lock_guard guard(mutex);
            if(auto live=target.lock())
            {
                if(!requested.load() || stopping){live->state.store(0);return;}
                live->state.store(3);
                error=reason;requested.store(false);failed.store(true);
            }
        };
        try
        {
            auto backend=pending->factory();
            std::vector<float> input(static_cast<size_t>(backend->info().hopSize),0.001f),output(input.size());
            // Validate actual device execution before handing ownership to the worker.
            for(int i=0;i<12;++i)backend->processHop(input.data(),output.data());
            backend->reset();pending->backend=std::move(backend);pending->state.store(2);
        }
        catch(const std::exception& e){loadFailed(e.what());}
        catch(...){loadFailed("Device initialization failed");}
        lock.lock();
    }
}
namespace
{
class SwitchingBackend final:public EnhancementBackend
{
public:
    SwitchingBackend(std::unique_ptr<EnhancementBackend> backend,BackendFactory factory,
                     std::shared_ptr<GpuController> control)
      :cpu(std::move(backend)),controller(std::move(control)),slot(controller->add(std::move(factory))),
       scratch(static_cast<size_t>(cpu->info().hopSize)){}
    const BackendInfo& info()const noexcept override{return cpu->info();}
    bool tryStartFinalHop(HopTask task,void* context)noexcept override
    {
        return controller->trySubmit(slot,task,context);
    }
    void waitForFinalHop()noexcept override { slot->finished.acquire(); }
    void reset()override
    {
        cpu->reset();
        mix=0;
        fresh=true;
        if(slot->state.load()!=2)return;
        try {slot->backend->reset();}
        catch(const std::exception& e){controller->fail(e.what());}
        catch(...){controller->fail("GPU state reset failed");}
    }
    bool copyStateFrom(const EnhancementBackend& other)override
    {
        auto* source=dynamic_cast<const SwitchingBackend*>(&other);
        if(!source)return false;
        // Each mono stream has independent caches, even when sessions are shared.
        const bool sourceReady=source->slot->state.load()==2;
        const bool targetReady=slot->state.load()==2;
        const auto& active=source->mix==1 && sourceReady ? *source->slot->backend : *source->cpu;
        if(!cpu->copyStateFrom(active))return false;
        // The CPU fork is now valid. A device-side failure must not make
        // StreamingEngine discard it and stop processing both channels.
        // An inactive device imports from the CPU on its first active hop.
        mix=0;
        fresh=source->fresh;
        if(sourceReady && targetReady && source->mix>0)
        {
            try
            {
                if(slot->backend->copyStateFrom(*source->slot->backend))
                    mix=source->mix;
                else
                    controller->fail("GPU stereo state transfer failed");
            }
            catch(const std::exception& e){controller->fail(e.what());}
            catch(...){controller->fail("GPU stereo state transfer failed");}
        }
        return true;
    }
    void processHop(const float* input,float* output)override
    {
        processRoomHop(input,output,nullptr);
    }
    void processRoomHop(const float* input,float* output,RoomLearning* room)override
    {
        const bool start=fresh;
        fresh=false;
        if(slot->state.load()!=2){cpu->processRoomHop(input,output,room);return;}
        auto& gpu=*slot->backend;
        const bool requested=controller->isRequested();
        if(mix==0 && !requested){cpu->processRoomHop(input,output,room);return;}
        bool cpuProduced=false;
        const bool deferCheckpoint=requested && mix==1 && gpu.canRetryFailedHop();
        try
        {
            if(mix==0)
            {
                const auto& a=cpu->info();const auto& b=gpu.info();
                if(a.sampleRate!=b.sampleRate || a.hopSize!=b.hopSize || a.intrinsicLatency!=b.intrinsicLatency
                   || a.schedulingAllowance!=b.schedulingAllowance || a.additionalTail!=b.additionalTail
                   || a.resamplingPhaseReference!=b.resamplingPhaseReference
                   || a.handlesSilenceInternally!=b.handlesSilenceInternally || !gpu.copyStateFrom(*cpu))
                    throw std::runtime_error("GPU stream state/timing mismatch");
                // A fade wholly inside a fresh stream's initial silence
                // would run two networks without producing audible samples.
                if(start && a.intrinsicLatency>=a.sampleRate/10)mix=1;
            }
            // Some backends already have an intact host-side input bank if
            // inference fails. Import it only on a handoff or a failed hop.
            else if(!deferCheckpoint) {DEREVERB_PROFILE_SCOPE(checkpoint);
                if(!cpu->copyStateFrom(gpu))throw std::runtime_error("GPU state transfer failed");}
            if(!requested || mix<1){cpu->processRoomHop(input,output,room);cpuProduced=true;}
            gpu.processRoomHop(input,scratch.data(),room);
            const auto step=1.f/static_cast<float>(std::max(1,info().sampleRate/10));
            for(int i=0;i<info().hopSize;++i)
            {
                mix=std::clamp(mix+(requested?step:-step),0.f,1.f);
                output[i]=mix==1 ? scratch[static_cast<size_t>(i)]
                    : output[i]+mix*(scratch[static_cast<size_t>(i)]-output[i]);
            }
        }
        catch(const std::exception& e)
        {
            // During a crossfade CPU already produced this hop.
            mix=0;controller->fail(e.what());
            if(!cpuProduced) {
                if(deferCheckpoint && !cpu->copyStateFrom(gpu))
                    throw std::runtime_error("GPU recovery state transfer failed");
                cpu->processRoomHop(input,output,room);
            }
        }
    }
private:
    std::unique_ptr<EnhancementBackend> cpu;
    std::shared_ptr<GpuController> controller;
    std::shared_ptr<GpuController::Slot> slot;
    std::vector<float> scratch;
    float mix=0;
    bool fresh=true;
};
}
std::unique_ptr<EnhancementBackend> makeGpuSwitchingBackend(std::unique_ptr<EnhancementBackend> cpu,
    BackendFactory factory,std::shared_ptr<GpuController> control)
{return std::make_unique<SwitchingBackend>(std::move(cpu),std::move(factory),std::move(control));}
}
