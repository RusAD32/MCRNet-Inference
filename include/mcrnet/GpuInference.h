#pragma once
#include "EnhancementBackend.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace dereverb
{
enum class GpuProvider { none, cuda, directML, coreML, migraphX, openVino, tensorRT };
// Discovery creates no model/session and submits no GPU work.
GpuProvider availableGpuProvider() noexcept;
const char* gpuProviderName(GpuProvider) noexcept;

class GpuController final
{
public:
    struct Slot;
    explicit GpuController(GpuProvider,std::string cacheDirectory={});
    ~GpuController();
    void setEnabled(bool);
    bool isRequested() const noexcept { return requested.load(); }
    enum class Route { cpu, loading, gpu, fallback };
    Route route() const noexcept;
    bool isLoading() const noexcept { return route() == Route::loading; }
    bool hasFailed() const noexcept { return failed.load(); }
    std::string status() const;
    void fail(const std::string&);
    std::shared_ptr<Slot> add(BackendFactory);
    bool trySubmit(const std::shared_ptr<Slot>&, EnhancementBackend::HopTask, void*) noexcept;
    const GpuProvider provider;
    const std::string cacheDirectory;
private:
    void run();
    std::atomic<bool> requested{false}, failed{false};
    mutable std::mutex mutex;
    std::condition_variable wake;
    std::vector<std::weak_ptr<Slot>> slots;
    std::shared_ptr<Slot> submitted;
    bool idle=false;
    std::string error;
    bool stopping=false;
    std::thread loader;
};

// CPU and GPU must implement exact stream-state transfer and identical timing.
std::unique_ptr<EnhancementBackend> makeGpuSwitchingBackend(
    std::unique_ptr<EnhancementBackend> cpu, BackendFactory gpu,
    std::shared_ptr<GpuController>);
}
