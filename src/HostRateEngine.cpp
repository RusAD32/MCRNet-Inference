#include "HostRateEngine.h"
#include <CDSPResampler.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
constexpr double transitionBandPercent = 3.0;
constexpr double stopbandAttenuationDb = 90.0;

int roundUp (int value, int multiple) noexcept { return ((value + multiple - 1) / multiple) * multiple; }

// r8brain compensates the FIR's signal delay, but initially returns no samples
// and later emits blocks. Bound the availability deficit, as PeakGuard does,
// using the fixed internal quantum rather than the host's variable block size.
int measureDeficit (r8b::CDSPResampler& resampler, int inputCount, int outputCount)
{
    std::vector<double> silence (static_cast<std::size_t> (inputCount), 0.0);
    const auto steps = 4096 + resampler.getInputRequiredForOutput (1) / inputCount + 1;
    int produced = 0, maximumDeficit = 0;
    for (int step = 1; step <= steps; ++step)
    {
        double* output = nullptr;
        produced += resampler.process (silence.data(), inputCount, output);
        maximumDeficit = std::max (maximumDeficit, step * outputCount - produced);
    }
    resampler.clear();
    return maximumDeficit;
}

class SampleFifo
{
public:
    void prepare (int capacity, int leadingZeros)
    {
        samples.resize (static_cast<std::size_t> (capacity));
        initialCount = leadingZeros;
        reset();
    }
    void reset() noexcept
    {
        std::fill (samples.begin(), samples.end(), 0.0f);
        read = 0;
        count = initialCount;
        write = initialCount % static_cast<int> (samples.size());
    }
    template <typename Input>
    bool transfer (const Input* input, int inputCount, float* output, int outputCount) noexcept
    {
        const auto capacity = static_cast<int> (samples.size());
        if (inputCount < 0 || count + inputCount > capacity || count + inputCount < outputCount)
            return false; // Fail visibly; never silently drop or insert samples.
        const auto firstWrite = std::min (inputCount, capacity - write);
        for (int i = 0; i < firstWrite; ++i)
            samples[static_cast<std::size_t> (write + i)] = static_cast<float> (input[i]);
        for (int i = firstWrite; i < inputCount; ++i)
            samples[static_cast<std::size_t> (i - firstWrite)] = static_cast<float> (input[i]);
        write += inputCount;
        if (write >= capacity) write -= capacity;
        count += inputCount;
        const auto firstRead = std::min (outputCount, capacity - read);
        std::copy_n (samples.data() + read, firstRead, output);
        std::copy_n (samples.data(), outputCount - firstRead, output + firstRead);
        read += outputCount;
        if (read >= capacity) read -= capacity;
        count -= outputCount;
        return true;
    }
private:
    std::vector<float> samples;
    int read = 0, write = 0, count = 0, initialCount = 0;
};

struct Channel
{
    std::unique_ptr<r8b::CDSPResampler> toModel, toHost;
    SampleFifo modelFifo, hostFifo, outputDelay;
    std::vector<double> input, processed;
    std::vector<float> model, delayedModel, output, dry;
};
}

struct HostRateEngine::Impl
{
    struct Timing { int input, output, total; };
    Timing timingFor (const BackendInfo& timing) const noexcept
    {
        const auto& active = engine->backendInfo();
        if (timing.sampleRate != modelRate || timing.hopSize != active.hopSize
            || timing.schedulingAllowance != active.schedulingAllowance)
            return { 0, 0, -1 };
        // Same scheduling reserve, including host block size, Safe and Async.
        const int engineDelay = engine->latencySamples() - active.intrinsicLatency + timing.intrinsicLatency;
        if (modelQuantum == 0) return { 0, 0, engineDelay };
        // Keep the FFT phase independent of host buffer size. Round the combined
        // model delay to whole quanta, placing extra padding after inference.
        const auto base = timing.resamplingPhaseReference > 0 ? timing.resamplingPhaseReference
            : roundUp (timing.intrinsicLatency + timing.schedulingAllowance, timing.hopSize);
        const auto input = roundUp (upDeficit + base, modelQuantum) - base;
        const auto delay = roundUp (input + engineDelay, modelQuantum);
        return { input, delay - input - engineDelay, hostQuantum + (delay / modelQuantum) * hostQuantum + downPadding };
    }

    Impl (StreamingEngine::Factory factory, int channels, double rate, bool startWorker, int maximumHostBlockSamples,
          double minimumSchedulingMs, bool synchronous, RoomMonitor* room)
        : hostRate (rate)
    {
        if (! supportsSampleRate (rate))
            throw std::runtime_error ("Unsupported session sample rate");
        // Inspect one backend before preparing host/model burst accounting.
        auto firstBackend = factory();
        modelRate = firstBackend->info().sampleRate;
        if (! std::isfinite (minimumSchedulingMs) || minimumSchedulingMs < 0 || minimumSchedulingMs > 500)
            throw std::runtime_error ("Scheduling headroom must be between 0 and 500 ms");
        const auto minimumSchedulingSamples = static_cast<int> (std::ceil (minimumSchedulingMs * modelRate / 1000.0));
        const auto makeEngine = [&] (int maximumModelBurst)
        {
            // StreamingEngine consumes the factory synchronously during construction.
            StreamingEngine::Factory preparedFactory = [&] () -> std::unique_ptr<EnhancementBackend>
            {
                if (firstBackend) return std::move (firstBackend);
                return factory();
            };
            engine = std::make_unique<StreamingEngine> (preparedFactory, channels, startWorker, maximumModelBurst,
                                                       minimumSchedulingSamples, synchronous, room);
        };
        if (static_cast<int> (rate) == modelRate)
        {
            makeEngine (std::max (0, maximumHostBlockSamples));
            latency = engine->latencySamples();
            tail = latency + engine->backendInfo().additionalTail;
            return;
        }
        const auto sourceRate = static_cast<int> (rate);
        const auto divisor = std::gcd (std::gcd (sourceRate, modelRate), 100);
        if (divisor < 25) throw std::runtime_error ("Unsupported sample-rate ratio");
        hostQuantum = sourceRate / divisor;
        modelQuantum = modelRate / divisor;
        const auto maximumModelBurst = maximumHostBlockSamples > 0
            ? ((maximumHostBlockSamples + hostQuantum - 1) / hostQuantum) * modelQuantum : 0;
        makeEngine (maximumModelBurst);
        conversion.resize (static_cast<std::size_t> (channels));
        modelPointers.resize (static_cast<std::size_t> (channels));
        for (auto& ch : conversion)
        {
            ch.toModel = std::make_unique<r8b::CDSPResampler> (rate, modelRate, hostQuantum,
                transitionBandPercent, stopbandAttenuationDb, r8b::fprLinearPhase);
            ch.toHost = std::make_unique<r8b::CDSPResampler> (modelRate, rate, modelQuantum,
                transitionBandPercent, stopbandAttenuationDb, r8b::fprLinearPhase);
            if (std::abs (ch.toModel->getLatencyFrac()) > 1e-12 || std::abs (ch.toHost->getLatencyFrac()) > 1e-12)
                throw std::runtime_error ("Expected zero fractional r8brain filter latency");
            ch.input.resize (static_cast<std::size_t> (hostQuantum));
            ch.processed.resize (static_cast<std::size_t> (modelQuantum));
            ch.model.resize (static_cast<std::size_t> (modelQuantum));
            ch.output.resize (static_cast<std::size_t> (hostQuantum), 0.0f);
        }
        upDeficit = measureDeficit (*conversion.front().toModel, hostQuantum, modelQuantum);
        downPadding = roundUp (measureDeficit (*conversion.front().toHost, modelQuantum, hostQuantum), hostQuantum);
        const auto timing = timingFor (engine->backendInfo());
        inputPadding = timing.input;
        modelOutputPadding = timing.output;
        latency = timing.total;
        // Include deep-filter support and a conservative full FIR-support
        // allowance. For our linear-phase converters, twice the startup input
        // lookahead bounds each filter's support; it can include extra block
        // buffering, which safely over-reports rather than clipping a tail.
        const auto converterSupport = 2.0 * (
            conversion.front().toModel->getInputRequiredForOutput (1)
            + conversion.front().toHost->getInputRequiredForOutput (1) * rate / modelRate);
        tail = latency + static_cast<int> (std::ceil (
            engine->backendInfo().additionalTail * rate / modelRate + converterSupport));
        for (std::size_t i = 0; i < conversion.size(); ++i)
        {
            auto& ch = conversion[i];
            ch.modelFifo.prepare (inputPadding + ch.toModel->getMaxOutLen (hostQuantum) + modelQuantum + 16, inputPadding);
            ch.hostFifo.prepare (downPadding + ch.toHost->getMaxOutLen (modelQuantum) + hostQuantum + 16, downPadding);
            if (modelOutputPadding > 0)
            {
                ch.outputDelay.prepare (modelOutputPadding + modelQuantum + 16, modelOutputPadding);
                ch.delayedModel.resize (static_cast<std::size_t> (modelQuantum));
            }
            ch.dry.resize (static_cast<std::size_t> (latency), 0.0f);
            modelPointers[i] = ch.model.data();
        }
    }

    void resetConversion() noexcept
    {
        for (auto& ch : conversion)
        {
            ch.toModel->clear(); ch.toHost->clear();
            ch.modelFifo.reset(); ch.hostFifo.reset();
            if (modelOutputPadding > 0) ch.outputDelay.reset();
            std::fill (ch.input.begin(), ch.input.end(), 0.0);
            std::fill (ch.processed.begin(), ch.processed.end(), 0.0);
            std::fill (ch.model.begin(), ch.model.end(), 0.0f);
            std::fill (ch.delayedModel.begin(), ch.delayedModel.end(), 0.0f);
            std::fill (ch.output.begin(), ch.output.end(), 0.0f);
            std::fill (ch.dry.begin(), ch.dry.end(), 0.0f);
        }
        position = dryPosition = 0;
        conversionFailed.store (false);
        engine->requestReset();
    }

    void convertQuantum (bool offline) noexcept
    {
        for (auto& ch : conversion)
        {
            double* output = nullptr;
            const auto produced = ch.toModel->process (ch.input.data(), hostQuantum, output);
            if (! ch.modelFifo.transfer (output, produced, ch.model.data(), modelQuantum))
            {
                conversionFailed.store (true);
                return;
            }
        }
        // Mix/gain belong at the host rate so 0% Strength/bypass preserve the
        // native original, including content above the model's Nyquist limit.
        engine->process (modelPointers.data(), modelQuantum, 1.0f, 1.0f, offline);
        for (auto& ch : conversion)
        {
            const auto* modelOutput = ch.model.data();
            if (modelOutputPadding > 0)
            {
                if (! ch.outputDelay.transfer (modelOutput, modelQuantum, ch.delayedModel.data(), modelQuantum))
                {
                    conversionFailed.store (true);
                    return;
                }
                modelOutput = ch.delayedModel.data();
            }
            std::transform (modelOutput, modelOutput + modelQuantum, ch.processed.begin(), [] (float x) { return static_cast<double> (x); });
            double* output = nullptr;
            const auto produced = ch.toHost->process (ch.processed.data(), modelQuantum, output);
            if (! ch.hostFifo.transfer (output, produced, ch.output.data(), hostQuantum))
            {
                conversionFailed.store (true);
                return;
            }
        }
    }

    void process (float* const* audio, int samples, float strength, float gain, bool offline, float cleanLevel, float reverbLevel,
                  SignalPeaks* peaks, bool liveBypass) noexcept
    {
        if (conversion.empty()) { engine->process (audio, samples, strength, gain, offline, cleanLevel, reverbLevel, peaks, liveBypass); return; }
        if (resetPending.exchange (false, std::memory_order_acq_rel)) resetConversion();
        strength = std::clamp (strength, 0.0f, 1.0f);
        for (int i = 0; i < samples; ++i)
        {
            mix += std::clamp (strength - mix, -mixStep, mixStep);
            cleanGain += std::clamp (cleanLevel - cleanGain, -mixStep, mixStep);
            reverbGain += std::clamp (reverbLevel - reverbGain, -mixStep, mixStep);
            dryMix += std::clamp ((liveBypass ? 1.f : 0.f) - dryMix, -mixStep, mixStep);
            outputGain += gainCoefficient * (gain - outputGain);
            const auto failed = conversionFailed.load() || engine->hasFailed();
            for (std::size_t channel = 0; channel < conversion.size(); ++channel)
            {
                auto& ch = conversion[channel];
                const auto input = std::isfinite (audio[channel][i]) ? audio[channel][i] : 0.0f;
                ch.input[static_cast<std::size_t> (position)] = input;
                const auto dry = ch.dry[static_cast<std::size_t> (dryPosition)];
                ch.dry[static_cast<std::size_t> (dryPosition)] = input;
                const auto wet = failed ? dry : ch.output[static_cast<std::size_t> (position)];
                const auto clean = dry + mix * (wet - dry);
                const auto reverb = dry - clean;
                if (peaks != nullptr) peaks->observe (input, clean, reverb);
                const auto result = (cleanGain * clean + reverbGain * reverb) * outputGain;
                audio[channel][i] = dryMix == 0.f ? result : std::lerp (result, dry, dryMix);
            }
            if (++dryPosition == latency) dryPosition = 0;
            if (++position == hostQuantum)
            {
                if (! failed) convertQuantum (offline);
                position = 0;
            }
        }
    }

    std::unique_ptr<StreamingEngine> engine;
    double hostRate;
    int modelRate = 48000, hostQuantum = 0, modelQuantum = 0, latency = 0, tail = 0, modelOutputPadding = 0;
    int upDeficit = 0, downPadding = 0;
    int position = 0, dryPosition = 0, inputPadding = 0;
    std::vector<Channel> conversion;
    std::vector<float*> modelPointers;
    std::atomic<bool> resetPending { false }, conversionFailed { false };
    float dryMix = 0.0f;
    float mix = 1.0f, outputGain = 1.0f;
    float cleanGain = 1.0f, reverbGain = 0.0f;
    float mixStep = static_cast<float> (1.0 / (0.010 * hostRate));
    float gainCoefficient = static_cast<float> (1.0 - std::exp (-1.0 / (0.0104 * hostRate)));
};

bool HostRateEngine::supportsSampleRate (double rate) noexcept
{
    return std::isfinite (rate) && rate >= 8000 && rate <= 384000
        && std::floor (rate) == rate && static_cast<int> (rate) % 25 == 0;
}
HostRateEngine::HostRateEngine (StreamingEngine::Factory f, int channels, double rate, bool worker, int maximumBlock,
                              double minimumSchedulingMs, bool synchronous, RoomMonitor* room)
    : impl (std::make_unique<Impl> (std::move (f), channels, rate, worker, maximumBlock,
                                   minimumSchedulingMs, synchronous, room)) {}
HostRateEngine::~HostRateEngine() = default;
void HostRateEngine::process (float* const* audio, int n, float mix, float gain, bool offline, float cleanLevel, float reverbLevel,
                             SignalPeaks* peaks, bool liveBypass) noexcept
{ impl->process (audio, n, mix, gain, offline, cleanLevel, reverbLevel, peaks, liveBypass); }
void HostRateEngine::setRoomLearning (bool active) noexcept { impl->engine->setRoomLearning (active); }
void HostRateEngine::requestRoomChange (int precedingHostDelay) noexcept
{
    if (impl->resetPending.exchange (false, std::memory_order_acq_rel)) impl->resetConversion();
    const auto offset = (impl->position + precedingHostDelay) * double (impl->modelRate) / impl->hostRate;
    impl->engine->requestRoomChange (impl->inputPadding + static_cast<int> (std::ceil (offset)));
}
void HostRateEngine::requestReset() noexcept
{
    if (impl->conversion.empty()) impl->engine->requestReset();
    else impl->resetPending.store (true, std::memory_order_release);
}
int HostRateEngine::latencyFor (const BackendInfo& timing) const noexcept { return impl->timingFor (timing).total; }
int HostRateEngine::latencySamples() const noexcept { return impl->latency; }
int HostRateEngine::tailSamples() const noexcept { return impl->tail; }
bool HostRateEngine::isResampling() const noexcept { return ! impl->conversion.empty(); }
double HostRateEngine::sampleRate() const noexcept { return impl->hostRate; }
const BackendInfo& HostRateEngine::backendInfo() const noexcept { return impl->engine->backendInfo(); }
double HostRateEngine::cpuLoad() const noexcept { return impl->engine->cpuLoad(); }
double HostRateEngine::maxHopMilliseconds() const noexcept { return impl->engine->maxHopMilliseconds(); }
uint64_t HostRateEngine::missedDeadlines() const noexcept { return impl->engine->missedDeadlines(); }
uint64_t HostRateEngine::droppedInputs() const noexcept { return impl->engine->droppedInputs(); }
bool HostRateEngine::hasFailed() const noexcept { return impl->conversionFailed.load() || impl->engine->hasFailed(); }
std::string HostRateEngine::error() const
{ return impl->conversionFailed.load() ? "Resampler FIFO accounting failed" : impl->engine->error(); }
}
