#pragma once

#include "RealFFT.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace dereverb
{
// Model IDs match the inference slots.
enum class RoomModel { wide = 0, alternate = 1, fast = 2, large = 3 };
enum class RoomQuality { standard = 0, light = 1, full = 2 };

// Read-only weight blobs. They must outlive the monitor and its streams.
// Standard mode needs none. Light uses broad, Full uses delay or adaptive.
struct RoomWeights
{
    std::span<const char> broad, delay, adaptive;
    // Optional Full estimators trained for the two Wide backbones. Keep the
    // shared delay estimator for Fast and for callers with the original set.
    std::span<const char> wideDelay {}, alternateDelay {};

    RoomWeights forModel (RoomModel model) const noexcept
    {
        auto result = *this;
        if (model == RoomModel::wide && ! wideDelay.empty()) result.delay = wideDelay;
        if (model == RoomModel::alternate && ! alternateDelay.empty()) result.delay = alternateDelay;
        return result;
    }
};

// The last reliable setup survives transport resets and travels with the
// project. It contains coefficients and band states, never waveform buffers.
struct RoomMonitor
{
    explicit RoomMonitor (RoomWeights = {});
    ~RoomMonitor();
    std::atomic<int> progress { 0 }; // 0 waiting, 1..99 collecting, -1 more audio needed, 100 applied
    std::atomic<uint64_t> missedFits { 0 };
    // Called at preparation. A stored setup only applies to its original
    // model and filter, even if a different layout has the same output delay.
    void configure (RoomModel, RoomQuality) noexcept;
    bool hasStoredProfile() const noexcept;
    bool hasProfile() const noexcept;
    // The lock protects all profiles. An empty channel may acquire its first estimate.
    bool frozen() const noexcept;
    bool takeNewProfile() noexcept;
    bool separateChannels() const noexcept;
    void forgetModel (RoomModel) noexcept;
    void forgetAll() noexcept; // Replace the entire bank on project load.
    void resetCapture() noexcept;
    bool freeze (bool enable) noexcept;
    std::vector<float> save (bool* wasFrozen = nullptr) const;
    bool restore (const void* data, size_t bytes, bool freezeOnLoad = false);
private:
    friend class RoomLearning;
    const RoomWeights weights;
    struct Store;
    std::unique_ptr<Store> store;
};

// One per independent MCRNet stream. The scheduler, not a particular
// device, owns the learner so a CPU/GPU crossfade records each hop only once.
class RoomLearning final
{
public:
    RoomLearning (RoomMonitor*, int channel);
    ~RoomLearning();
    RoomLearning (const RoomLearning&) = delete;
    RoomLearning& operator= (const RoomLearning&) = delete;

    void reset() noexcept;
    void copyStateFrom (const RoomLearning&) noexcept;
    bool acceptsBandSize (size_t elements) const noexcept;
    void beginHop (const float* input, bool learn, bool change, bool offline, bool linked) noexcept;
    bool clearBands() const noexcept;
    const float* initialBand (int layer) const noexcept;
    bool captureDue() const noexcept;
    void captureBands (const float*, const float*) noexcept;
    // Called after inference, before inverse FFT/overlap-add. Wet is the
    // interleaved spectrum at input time. The estimate trails by 2, 8, 94 or 160 hops.
    void processFrame (const float* wet, RealFFT::Complex* estimate, const float* window,
                       RealFFT& fft) noexcept;
    // Once per completed output hop, after any device crossfade.
    void finishHop (float* output) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
