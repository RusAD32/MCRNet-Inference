#pragma once

#include "StreamingEngine.h"
#include <memory>

namespace dereverb
{
// Host sample-rate boundary, independent of the inference backend. 48 kHz
// goes directly to the existing engine. Other rates use persistent r8brain
// streams around it, mixing against a native-rate, latency-matched dry path.
class HostRateEngine final
{
public:
    HostRateEngine (StreamingEngine::Factory, int channels, double hostSampleRate,
                    bool startWorker = true, int maximumHostBlockSamples = 0,
                    double minimumSchedulingMs = 0, bool synchronous = false, RoomMonitor* = nullptr);
    ~HostRateEngine();
    HostRateEngine (const HostRateEngine&) = delete;
    HostRateEngine& operator= (const HostRateEngine&) = delete;
    static bool supportsSampleRate (double) noexcept;
    // Linear stem gains: clean is the result after Strength; reverb is the
    // latency-aligned native input minus clean. Master gain follows the sum.
    void process (float* const*, int samples, float strength, float gain, bool offline,
                  float cleanLevel = 1.0f, float reverbLevel = 0.0f,
                  SignalPeaks* peaks = nullptr, bool liveBypass = false) noexcept;
    void requestReset() noexcept;
    void setRoomLearning (bool active) noexcept;
    void requestRoomChange (int precedingHostDelay) noexcept;
    int latencySamples() const noexcept;
    // Alternative models must share this stream's rate, hop and scheduling allowance.
    int latencyFor (const BackendInfo&) const noexcept;
    int tailSamples() const noexcept;
    bool isResampling() const noexcept;
    double sampleRate() const noexcept;
    const BackendInfo& backendInfo() const noexcept;
    double cpuLoad() const noexcept;
    double maxHopMilliseconds() const noexcept;
    uint64_t missedDeadlines() const noexcept;
    uint64_t droppedInputs() const noexcept;
    bool hasFailed() const noexcept;
    std::string error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
