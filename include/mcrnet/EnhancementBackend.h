#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace dereverb
{
class RoomLearning;
// The scheduler owns host buffering. Backends own model state, transforms and
// model-specific lookahead. A future GPU backend implements this same contract;
// it may advertise a different hop, intrinsic delay and scheduling allowance.
struct BackendInfo
{
    std::string name;
    int sampleRate;
    int hopSize;
    int intrinsicLatency;
    int schedulingAllowance;
    // Output support beyond the nominal signal delay (e.g. deep-filter taps).
    int additionalTail = 0;
    // Preserve the input resampler/FFT phase when a wrapper adds output delay.
    int resamplingPhaseReference = 0;
    // Keep the audio/resampler timeline running through zeros. This backend
    // owns any neural pause/resume policy; the processor must not reset it.
    bool handlesSilenceInternally = false;
};

class EnhancementBackend
{
public:
    virtual ~EnhancementBackend() = default;
    virtual const BackendInfo& info() const noexcept = 0;
    virtual void reset() = 0;
    // Optional exact stream-state copy between instances of the same model.
    // Called on the inference worker, before processing a diverging stereo hop.
    // Returning false disables the dual-mono optimization for this backend.
    virtual bool copyStateFrom (const EnhancementBackend&) { return false; }
    // Opt in only when a failed call leaves a host-readable state from
    // which a different backend can retry the same input hop exactly.
    virtual bool canRetryFailedHop() const noexcept { return false; }
    // At an exact callback boundary a ready device can start the final
    // complete hop before the host asks for its output. The caller owns all
    // buffers and waits before its next access or teardown. No extra delay.
    using HopTask = void (*) (void*) noexcept;
    virtual bool tryStartFinalHop (HopTask, void*) noexcept { return false; }
    virtual void waitForFinalHop() noexcept {}
    // Called on the worker before crossfading to an asynchronously loaded model.
    virtual bool readyForSelection() { return true; }
    // One mono hop in/out, on the processing thread that owns this stream.
    // Output has the fixed intrinsicLatency advertised above.
    virtual void processHop (const float* input, float* output) = 0;
    // Optional side information for Wide and Large MCRNet. A device switch passes the
    // same per-stream learner to both backends during its short crossfade.
    virtual void processRoomHop (const float* input, float* output, RoomLearning*)
    {
        processHop (input, output);
    }
};

using BackendFactory = std::function<std::unique_ptr<EnhancementBackend>()>;
// Zero or no callback means continuous processing. Positive values are ms.
using SilenceTail = std::function<int()>;
int defaultInferenceThreads() noexcept;
}
