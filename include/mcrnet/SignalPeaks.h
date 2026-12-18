#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace dereverb
{
// Peaks at the host rate. Stems are measured after Strength, before their
// faders, Enable switches and master gain. No additional audio buffers.
struct SignalPeaks
{
    float input = 0, clean = 0, reverb = 0, output = 0;
    void observe (float in, float cleaned, float removed) noexcept
    {
        const auto peak = [] (float current, float value)
        {
            return std::isfinite (value) ? std::max (current, std::abs (value)) : current;
        };
        input = peak (input, in);
        clean = peak (clean, cleaned);
        reverb = peak (reverb, removed);
    }
};

}
