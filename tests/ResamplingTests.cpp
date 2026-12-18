#include "HostRateEngine.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
void require (bool ok, const char* message) { if (! ok) throw std::runtime_error (message); }

// A known model delay, with no neural changes to obscure resampler alignment.
class DelayedIdentity final : public dereverb::EnhancementBackend
{
public:
    explicit DelayedIdentity (float gain = 1.0f) : outputGain (gain) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { std::fill (delay.begin(), delay.end(), 0.0f); position = 0; }
    void processHop (const float* input, float* output) override
    {
        for (int i = 0; i < 480; ++i)
        {
            output[i] = outputGain * delay[static_cast<std::size_t> (position)];
            delay[static_cast<std::size_t> (position)] = input[i];
            position = (position + 1) % 2400;
        }
    }
private:
    const dereverb::BackendInfo description { "identity at model rate", 48000, 480, 2400, 3360 };
    std::vector<float> delay = std::vector<float> (2400);
    int position = 0;
    float outputGain;
};

using Audio = std::vector<std::vector<float>>;
auto factory() { return [] { return std::make_unique<DelayedIdentity>(); }; }
Audio render (dereverb::HostRateEngine& engine, Audio audio, bool variableBlocks, float mix = 1.0f,
              float cleanLevel = 1.0f, float reverbLevel = 0.0f, dereverb::SignalPeaks* peaks = nullptr)
{
    const int blocks[] { 1, 7, 17, 257, 1024, 4097, 64 };
    int pos = 0, block = 0;
    while (pos < static_cast<int> (audio[0].size()))
    {
        const auto n = std::min (variableBlocks ? blocks[block++ % 7] : 1, static_cast<int> (audio[0].size()) - pos);
        float* pointers[] { audio[0].data() + pos, audio.size() == 2 ? audio[1].data() + pos : nullptr };
        engine.process (pointers, 0, mix, 1.0f, true);
        engine.process (pointers, n, mix, 1.0f, true, cleanLevel, reverbLevel, peaks);
        pos += n;
    }
    require (! engine.hasFailed(), engine.error().c_str());
    require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Resampling caused dropped/late model hops");
    return audio;
}

void testRate (int rate, int channels)
{
    const auto count = rate;
    const auto impulse = rate / 4;
    Audio source (static_cast<std::size_t> (channels), std::vector<float> (static_cast<std::size_t> (count)));
    source[0][static_cast<std::size_t> (impulse)] = 0.5f;
    dereverb::HostRateEngine a (factory(), channels, rate, false);
    dereverb::HostRateEngine b (factory(), channels, rate, false);
    const auto one = render (a, source, false);
    const auto varied = render (b, source, true);
    require (one == varied, "Output depends on host block partitioning");
    const auto peak = static_cast<int> (std::max_element (one[0].begin(), one[0].end()) - one[0].begin());
    require (peak == impulse + a.latencySamples(), "Resampler impulse does not match reported PDC");
    require (a.isResampling() == (rate != 48000), "48 kHz did not bypass the resampler");
    if (channels == 2)
        for (auto sample : one[1]) require (sample == 0.0f, "Cross-channel leakage");

    a.requestReset();
    const auto reset = render (a, source, true);
    require (reset == varied, "Reset retained stale resampler/model data");

    b.requestReset();
    const auto dry = render (b, source, true, 0.0f);
    for (int i = 0; i < count; ++i)
    {
        const auto expected = i == impulse + b.latencySamples() ? 0.5f : 0.0f;
        require (dry[0][static_cast<std::size_t> (i)] == expected, "0% Strength did not preserve native dry audio/PDC");
    }
    std::cout << rate << " Hz / " << channels << " channels: latency " << a.latencySamples()
              << " samples (" << 1000.0 * a.latencySamples() / rate << " ms), block/reset/dry/impulse checks passed\n";
}

void testSpectrum()
{
    constexpr int rate = 96000;
    for (const double frequency : { 1000.0, 36000.0 })
    {
        Audio source (1, std::vector<float> (rate));
        for (int n = 0; n < rate; ++n)
            source[0][static_cast<std::size_t> (n)] = static_cast<float> (0.1 * std::sin (2.0 * std::numbers::pi * frequency * n / rate));
        dereverb::HostRateEngine engine (factory(), 1, rate, false);
        const auto output = render (engine, source, true);
        double energy = 0.0;
        int samples = 0;
        for (int n = engine.latencySamples() + rate / 5; n < rate; ++n)
        {
            const auto value = output[0][static_cast<std::size_t> (n)];
            const auto expected = frequency < 24000.0 ? source[0][static_cast<std::size_t> (n - engine.latencySamples())] : 0.0f;
            energy += (value - expected) * (value - expected);
            ++samples;
        }
        const auto rms = std::sqrt (energy / samples);
        require (rms < 1e-5, frequency < 24000 ? "Passband phase/gain error" : "Above-model-Nyquist tone was not rejected");
        std::cout << frequency << " Hz tone: error RMS " << rms << '\n';
    }
}

void testCleanAndRemoved()
{
    for (const int rate : { 44100, 48000, 96000 })
      for (const float strength : { 0.37f, 1.0f })
    {
        Audio source (2, std::vector<float> (static_cast<std::size_t> (rate / 2)));
        // Leave room for gain smoothing before the input signal begins.
        for (int i = rate / 10; i < rate / 2; ++i)
            for (int ch = 0; ch < 2; ++ch)
                source[static_cast<std::size_t> (ch)][static_cast<std::size_t> (i)]
                    = static_cast<float> (0.1 * std::sin (0.11 * i + ch));
        const auto run = [&] (float clean, float removed, bool blocks)
        {
            dereverb::HostRateEngine engine ([] { return std::make_unique<DelayedIdentity> (0.25f); }, 2, rate, false);
            return render (engine, source, blocks, strength, clean, removed);
        };
        const auto clean = run (1, 0, true);
        const auto removed = run (0, 1, true);
        const auto sum = run (1, 1, true);
        const auto muted = run (0, 0, true);
        require (removed == run (0, 1, false), "Delta depends on host block size");
        dereverb::HostRateEngine timing (factory(), 2, rate, false);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < rate / 2; ++i)
            {
                const auto index = static_cast<std::size_t> (i);
                const auto channel = static_cast<std::size_t> (ch);
                const auto dry = i < timing.latencySamples() ? 0.0f
                    : source[channel][static_cast<std::size_t> (i - timing.latencySamples())];
                require (std::abs (clean[channel][index] + removed[channel][index] - dry) < 1e-7f,
                         "Clean plus removed does not reconstruct latency-aligned native input");
                require (std::abs (sum[channel][index] - dry) < 1e-7f,
                         "Both stems at unity do not reconstruct native input");
                require (muted[channel][index] == 0.0f, "Both muted stems leaked audio");
            }
    }
}

void testSignalMeters()
{
    for (const int rate : { 44100, 48000, 96000 })
    {
        Audio source (2, std::vector<float> (static_cast<std::size_t> (rate / 2)));
        for (int i = rate / 10; i < rate * 3 / 10; ++i)
        {
            source[0][static_cast<std::size_t> (i)] = static_cast<float> (0.12 * std::sin (i * 0.019));
            source[1][static_cast<std::size_t> (i)] = static_cast<float> (0.3 * std::sin (i * 0.031));
        }
        const auto make = [] { return std::make_unique<DelayedIdentity> (0.5f); };
        dereverb::HostRateEngine metered (make, 2, rate, false), plain (make, 2, rate, false),
                                 clean (make, 2, rate, false), removed (make, 2, rate, false);
        dereverb::SignalPeaks peaks;
        const auto muted = render (metered, source, true, 1, 0, 0, &peaks);
        const auto unmetered = render (plain, source, true, 1, 0, 0);
        require (muted == unmetered, "Enabling meters changed audio samples");
        const auto cleanAudio = render (clean, source, true);
        const auto reverbAudio = render (removed, source, true, 1, 0, 1);
        dereverb::HostRateEngine activeMetered (make, 2, rate, false), activePlain (make, 2, rate, false);
        dereverb::SignalPeaks activePeaks;
        const auto audibleMetered = render (activeMetered, source, true, 0.37f, 0.7f, 0.4f, &activePeaks);
        const auto audiblePlain = render (activePlain, source, true, 0.37f, 0.7f, 0.4f);
        require (audibleMetered == audiblePlain, "Metering changed nonzero audio with mixed stem gains");
        const auto maximum = [] (const Audio& audio)
        {
            float peak = 0;
            for (const auto& channel : audio) for (const auto sample : channel) peak = std::max (peak, std::abs (sample));
            return peak;
        };
        require (maximum (muted) == 0, "Disabled stems leaked audio during metering");
        require (peaks.input == maximum (source), "Input meter missed the louder stereo channel");
        require (std::abs (peaks.clean - maximum (cleanAudio)) < 1e-7f, "Clean meter does not measure actual pre-fader signal");
        require (std::abs (peaks.reverb - maximum (reverbAudio)) < 1e-7f, "Reverb meter does not measure actual removed signal while muted");
        require (peaks.clean > 0.01f && peaks.reverb > 0.01f, "Muted stem meters should still show activity");
    }
}

}

void testExtraHeadroom()
{
    for (int rate : {44100, 48000, 96000})
    {
        dereverb::HostRateEngine normal(factory(),1,rate,false,32);
        dereverb::HostRateEngine extra(factory(),1,rate,false,32,120.0);
        require(extra.latencySamples()>normal.latencySamples(),"Extra headroom not reported to host");
        Audio source(1,std::vector<float>(rate));source[0][rate/4]=.5f;
        auto result=render(extra,source,true,0.f);
        const int peak=static_cast<int>(std::max_element(result[0].begin(),result[0].end())-result[0].begin());
        require(peak==rate/4+extra.latencySamples(),"Extra headroom broke resampled dry alignment");
    }
}

int main()
{
    try
    {
        for (const int rate : { 8000, 11025, 12000, 16000, 22050, 24000, 32000,
                               44100, 44125, 48000, 64000, 88200, 96000, 128000,
                               176400, 192000, 352800, 384000 })
            for (const int channels : { 1, 2 }) testRate (rate, channels);
        testExtraHeadroom();
        testSpectrum();
        testCleanAndRemoved();
        testSignalMeters();
        for (const double invalid : { 0.0, 1000.0, 44101.0, 48000.5, std::numeric_limits<double>::infinity() })
            require (! dereverb::HostRateEngine::supportsSampleRate (invalid), "Invalid sample rate accepted");
        std::cout << "PASS: r8brain round-trip, rate conversion, native dry, resets, partition invariance, channel isolation, anti-aliasing\n";
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
