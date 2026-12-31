#pragma once
#include "EnhancementBackend.h"
#include "GpuInference.h"
#include <chrono>
namespace dereverb {
struct TcnStreamIdentity {const void* data=nullptr;std::size_t bytes=0;std::shared_ptr<const void> owner{};};
struct TcnGpuOptions {bool residentState=true;bool cudaGraph=false;bool preparedCoreML=true;bool shareCoreMLSession=false;std::string engineCachePath;std::string cachePrefix;bool cudaBlockingWait=true;};
enum class SpectrumLayout { memoryTcn, plainTcn, mel, lookaheadMel, compactPreview, largeJoint };
// Optional CPU session sharing. Create one token per engine, shared by its
// channels. Report active transport, offline processing and live input from
// the host callback. Stopped hosts can cease delivering callbacks entirely.
struct CpuSharing {
    using Clock = std::chrono::steady_clock;
    void markActive() noexcept { lastActive.store(Clock::now().time_since_epoch().count()); }
    std::atomic<Clock::rep> lastActive{0};
    std::atomic<int> streams{1};
    std::atomic<bool> resizeFailed{false};
    std::weak_ptr<void> session; // Diagnostics only, assigned during factory creation.
};
// Describe a model without loading its weights or creating a session.
BackendInfo newTcnTiming(SpectrumLayout, int modelHop);
// GPU resources are shared using the immutable embedded model address as identity.
// Keep model bytes and their address stable for the lifetime of these factories.
BackendFactory makeNewTcnFactory(const void* data, std::size_t bytes, bool openvino,
                                      const char* label, int modelHop, int hidden, int threads=0, SilenceTail tail={},
                                      GpuProvider gpu=GpuProvider::none,TcnStreamIdentity identity={},TcnGpuOptions options={},
                                      SpectrumLayout layout=SpectrumLayout::memoryTcn, std::shared_ptr<CpuSharing> sharing={});
}
