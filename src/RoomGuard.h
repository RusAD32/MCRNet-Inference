#pragma once

#include "RealFFT.h"
#include "MCRNetHistory.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>

namespace dereverb
{
// Compare the microphone within Large's preview budget to fade a stale
// estimate when the acoustic space changes.
// It only scales the *difference* between corrected and original neural output.
class MicrophoneCheck
{
    static constexpr int hop = 512, span = 16, stride = 4, fftSize = span * hop;
    static constexpr int lower = 25, upper = 2048, width = upper - lower; // 150 Hz .. 12 kHz
    static constexpr bool shortPreview = LargeHistory::preview == 94;
    static constexpr int reference = 376, future = shortPreview ? 80 : 144, period = 16, radius = 20;
    static constexpr int pastRows = (reference - future - span) / stride + 1;
    static_assert (future + 12 < LargeHistory::preview + 5);
    static constexpr int frames = (reference + future + period) / stride;
    using Feature = std::array<float, width>;
    struct Row { Feature power {}; float level = 0.f; };
    struct Embedding
    {
        Feature sum {}, detail {};
        int64_t first = 0, last = 0, next = 0;
        float peak = 0.f, weight = 0.f;
    };
    struct State
    {
        int64_t received = 0, target = -1;
        std::array<float, fftSize> samples {};
        std::array<Row, frames> rows {};
        std::array<Embedding, 2> stats {};
        std::array<float, 64> confidence {};
        float stable = 1.f;
        int hold = 0;
        bool weak = false;
    } s;
    RealFFT fft { fftSize };
    std::array<float, fftSize> window {}, time {};
    std::array<RealFFT::Complex, fftSize / 2 + 1> bins {};
    std::array<float, radius * 2 + 1> smooth {};

    void analyze() noexcept
    {
        const auto start = int (s.received % span) * hop;
        for (int j = 0; j < fftSize; ++j) time[j] = s.samples[(start+j) % fftSize] * window[j];
        fft.forward (time.data(), bins.data());
        auto& row = s.rows[((s.received - span) / stride) % frames];
        float level = 0;
        for (int i = 0; i < upper; ++i)
        {
            const float p = bins[i].r * bins[i].r + bins[i].i * bins[i].i;
            level += p;
            if (i >= lower) row.power[i - lower] = p;
        }
        row.level = level / upper;
    }

    void start (Embedding& e, int64_t from, int64_t to) noexcept
    {
        e.first = e.next = from / stride;
        e.last = (to - span) / stride + 1;
        e.peak = 1.e-20f;
        e.weight = 0;
        e.sum.fill (0);
        for (auto k = e.first; k < e.last; ++k)
            e.peak = std::max (e.peak, s.rows[k % frames].level);
    }

    void accumulate (Embedding& e, int n) noexcept
    {
        for (; e.next < e.last && n > 0; ++e.next, --n)
        {
            const auto& row = s.rows[e.next % frames];
            const auto w = std::min (1.f, std::sqrt (row.level / e.peak) * 10.f);
            e.weight += w;
            const auto floor = row.level * .00005f + e.peak * 1.e-7f;
            for (int i = 0; i < width; ++i) e.sum[i] += w * std::log (row.power[i] + floor);
        }
    }

    void finish (Embedding& e) noexcept
    {
        for (auto& f : e.sum) f /= e.weight + 1.e-12f;
        for (int i = 0; i < width; ++i)
        {
            double value = 0;
            for (int d = -radius; d <= radius; ++d)
            {
                const int k = i+d;
                const int ix = k < 0 ? -1-k : k >= width ? 2*width-1-k : k;
                value += smooth[radius+d] * e.sum[ix];
            }
            e.detail[i] = std::clamp (e.sum[i] - float (value), -2.f, 2.f);
        }
    }

    void compare() noexcept
    {
        const auto& a = s.stats[0];
        const auto& b = s.stats[1];
        double xx = 0, xy = 0, yy = 0;
        for (int i = 0; i < width; ++i)
        {
            xx += a.detail[i] * a.detail[i];
            xy += a.detail[i] * b.detail[i];
            yy += b.detail[i] * b.detail[i];
        }
        const float q = std::min (a.peak, b.peak) < 1.e-12f ? -1.f : float (xy / (std::sqrt (xx*yy) + 1.e-18));
        // Short windows have lower correlation even within a fixed room.
        // Tolerate a single marginal reading, but keep the veto in effect
        // for persistent weakness and until three clear decisions follow.
        constexpr float floor = shortPreview ? .12f : .2f;
        auto target = q < -.98f ? s.stable : std::clamp ((q - floor) / floor, 0.f, 1.f);
        const bool weak = shortPreview && q >= -.98f && q <= .2f;
        if (target == 0 || (weak && (s.hold > 0 || s.weak)))
        {
            s.hold = shortPreview ? 3 : 9;
            target = 0.f;
        }
        else if (s.hold > 0) { --s.hold; target = 0; }
        s.weak = weak;
        for (int j = 0; j < period; ++j)
            s.confidence[(s.target+j) % s.confidence.size()] = s.stable + std::min (1.f, j / 8.f) * (target - s.stable);
        s.stable = target;
    }

public:
    MicrophoneCheck()
    {
        for (int i = 0; i < fftSize; ++i)
            window[i] = float (.5 - .5 * std::cos (2 * std::numbers::pi * i / (fftSize-1)));
        double total = 0;
        constexpr double sigma = fftSize * 30. / 48000;
        for (int i = -radius; i <= radius; ++i)
            total += smooth[radius+i] = float (std::exp (-.5*i*i / (sigma*sigma)));
        for (auto& k : smooth) k /= float (total);
        reset();
    }

    void reset() noexcept
    {
        s.received = 0;
        s.target = -1;
        s.stable = 1;
        s.hold = 0;
        s.weak = false;
        s.confidence.fill (1);
    }
    void copyFrom (const MicrophoneCheck& other) noexcept { s = other.s; }
    void observe (const float* input) noexcept
    {
        std::copy_n (input, hop, s.samples.data() + (s.received % span) * hop);
        ++s.received;
        if (s.received >= span && s.received % stride == 0) analyze();
        const auto i = s.received - future;
        if (i < reference) return;
        // Spread the logarithms over eleven hops. Even the last step uses
        // only samples from [target-376,target-future) and [target,target+future).
        const auto step = (i - reference) % period;
        if (step == 0)
        {
            s.target = i;
            start (s.stats[0], i - reference, i - future);
            start (s.stats[1], i, i + future);
        }
        if (step < 11)
        {
            accumulate (s.stats[0], (pastRows + 10) / 11);
            accumulate (s.stats[1], 3);
        }
        if (step == 11) finish (s.stats[0]);
        if (step == 12) { finish (s.stats[1]); compare(); }
    }
    float confidence() const noexcept
    {
        const auto out = s.received - 1 - LargeHistory::preview - 5;
        return out < reference ? 1.f : s.confidence[out % s.confidence.size()];
    }
};

class RoomGuard
{
public:
    explicit RoomGuard (bool large) : check (large ? std::make_unique<MicrophoneCheck>() : nullptr)
    {
        for (int j = 0; j < 64; ++j) transition[j] = float (.5 + .5 * std::cos (std::numbers::pi*j / 63.));
    }
    void reset() noexcept
    {
        if (check) check->reset();
        peak = 0.f;
        lastGain = trust = 1.f;
    }
    void copyFrom (const RoomGuard& other) noexcept
    {
        if (check) check->copyFrom (*other.check);
        peak = other.peak;
        lastGain = other.lastGain;
        trust = other.trust;
    }
    void observe (const float* input) noexcept { if (check) check->observe (input); }
    // Both hops are already complete. Restrict boosts in quiet parts, then
    // ramp the microphone confidence over this hop. No extra lookahead.
    void apply (float* y, const float* original, bool corrected) noexcept
    {
        const auto next = check ? check->confidence() : 1.f;
        constexpr int length = 128;
        for (int i = 0; i < 512; i += length)
        {
            float a = 0, b = 0;
            for (int j = i; j < i + length; ++j)
            {
                a += original[j] * original[j];
                if (corrected) b += y[j] * y[j];
            }
            const auto x = std::sqrt (std::max (a / length, 1.e-20f));
            constexpr float decay = 0.998153314f; // 2 ^ (-128 / 48000)
            peak = std::max (x, decay * peak);
            if (! corrected) { lastGain = 1.f; continue; }
            const auto quiet = std::clamp ((.14f - x / std::max (peak, 1.e-8f)) / .11f, 0.f, 1.f);
            const auto gain = 1.f - quiet * std::max (0.f, 1.f - x / std::sqrt (std::max (b / length, 1.e-20f)));
            for (int j = 0; j < length; ++j)
            {
                const auto k = i+j;
                const auto g = j < 64 ? gain + (lastGain-gain) * transition[j] : gain;
                const auto w = trust + (next - trust) * (k / 512.f);
                const auto v = g * y[k];
                y[k] = w == 1.f ? v : original[k] + w * (v - original[k]);
            }
            lastGain = gain;
        }
        trust = next;
    }
private:
    std::unique_ptr<MicrophoneCheck> check;
    std::array<float, 64> transition {};
    float peak = 0, lastGain = 1, trust = 1;
};
}
