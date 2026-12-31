#pragma once
#include "EnhancementBackend.h"
#include "GpuInference.h"
#include <array>
#include <chrono>
namespace dereverb {
// Optional export metadata for Wide models with three eight-hop shift queues.
// The six byte positions are the ONNX sequence dimensions of the three inputs
// and outputs. A zero-initialized descriptor always uses the original graph.
using PreviewDimensions = std::array<std::size_t, 6>;
struct MCRNetGpuOptions {
    bool residentState = true;
    bool cudaGraph = false;
    bool shareCoreMLSession = false;
    std::string engineCachePath;
    std::string cachePrefix;
    bool cudaBlockingWait = true;
    PreviewDimensions previewDimensions {};
};
enum class SpectrumLayout { lookaheadMel, compactPreview, largeJoint };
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
BackendInfo mcrnetTiming(SpectrumLayout, int modelHop);
// A file-backed model needs an owner when a shared CPU pool can recompile it.
// Embedded models have static storage. The weights identify the session.
BackendFactory makeMCRNetFactory(const void* data, std::size_t bytes, bool openvino,
                                 const char* label, int modelHop, int hidden, int threads, SilenceTail tail,
                                 GpuProvider gpu, std::shared_ptr<const void> owner, MCRNetGpuOptions options,
                                 SpectrumLayout layout, std::shared_ptr<CpuSharing> sharing={});
}
