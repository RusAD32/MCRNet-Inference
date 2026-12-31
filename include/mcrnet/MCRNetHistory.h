#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dereverb
{
// The three compact decoder inputs are consumed two steps after encoding.
// One step is in the normal next-state bank. Exchange it with this extra step
// without changing any address bound to the inference runtime.
struct CompactHistory
{
    CompactHistory() : lag { std::vector<float> (1537 * 2), std::vector<float> (1537 * 16),
                             std::vector<float> (96 * 48) } {}
    void reset() noexcept
    {
        for (auto& v : lag) std::fill (v.begin(), v.end(), 0.f);
    }
    template<class Write>
    void advance (Write write) noexcept
    {
        for (int i = 0; i < 3; ++i)
            std::swap_ranges (lag[i].begin(), lag[i].end(), write (5 + i));
    }
    std::array<std::vector<float>, 3> lag;
};

// Large Joint's long delay lines are outside the exported one-step graph.
// Only the requested features cross the inference boundary. Never shift the
// entire encoder sequence or feed synthesized audio back into it.
class LargeHistory
{
public:
#ifdef MCRNET_LARGE_PREVIEW_HOPS
    static constexpr int preview = MCRNET_LARGE_PREVIEW_HOPS;
#else
    static constexpr int preview = 160;
#endif
    static_assert (preview == 94 || preview == 160);
private:
    static constexpr int bands = 96, code = 32, width = 128;
    static constexpr std::array<int, 7> dilations { 1, 2, 4, 8, 16, 32, 17 };
    // The four historical taps are relative to the output frame. The fifth
    // tap is the current encoder output. The dense decoder spans 160 hops.
    static constexpr std::array<int, 4> ages { preview+192, preview+64, preview-8, preview-40 };
    struct Ring
    {
        int stride, capacity, head = 0, filled = 0;
        std::vector<float> data;
        Ring (int size, int frames)
            : stride (size), capacity (frames), data (size_t (size) * (frames + 1)) {}
        void reset() noexcept { head = filled = 0; }
        const float* past (int distance) const noexcept
        {
            // The final row is always zero. A seek invalidates all prior
            // values instantly without clearing tens of MB in the callback.
            return data.data() + stride * (filled < distance ? capacity
                                          : (head + capacity - distance) % capacity);
        }
        void push (const float* src) noexcept
        {
            std::copy_n (src, stride, data.data() + head * stride);
            head = (head + 1) % capacity;
            filled = std::min (filled + 1, capacity);
        }
        void copyFrom (const Ring& other, bool latestOnly) noexcept
        {
            head = other.head;
            filled = other.filled;
            const auto first = latestOnly ? (head + capacity - 1) % capacity : 0;
            const auto rows = latestOnly ? 1 : filled;
            std::copy_n (other.data.data() + first * stride, rows * stride, data.data() + first * stride);
        }
    };
    std::vector<Ring> rings;
    // Positions alone cannot distinguish unrelated recordings or opposite
    // channels. Identify the exact prefix shared by a stream and its backup.
    // Revision zero always represents an empty history.
    inline static std::atomic<uint64_t> nextRevision { 1 };
    uint64_t revision = 0, parent = 0;
public:
    LargeHistory()
    {
        rings.reserve (11);
        for (int size : { 1537 * 2, 1537 * 16, bands * 448 }) rings.emplace_back (size, preview);
        rings.emplace_back (bands * code, ages[0]);
        for (int d : dilations) rings.emplace_back (bands * width, 2 * d);
    }
    void reset() noexcept
    {
        revision = parent = 0;
        for (auto& r : rings) r.reset();
    }
    void copyFrom (const LargeHistory& other) noexcept
    {
        if (revision == other.revision) return;
        // Normally the CPU checkpoint is one hop behind. During a crossfade
        // both engines may have written a different last row to the same prefix.
        // A fork or switch from a different prefix still needs a full copy.
        const auto latestOnly = other.revision != 0
                             && (revision == other.parent || (revision != 0 && parent == other.parent));
        for (size_t i = 0; i < rings.size(); ++i) rings[i].copyFrom (other.rings[i], latestOnly);
        parent = other.parent;
        revision = other.revision;
    }
    template<class Write>
    void prepare (Write write) const noexcept
    {
        for (int i = 0; i < 3; ++i)
            std::copy_n (rings[i].past (preview), rings[i].stride, write (i));
        auto* prior = write (3);
        for (int j = 0; j < 4; ++j)
        {
            const auto* src = rings[3].past (ages[j]);
            for (int b = 0; b < bands; ++b)
                std::copy_n (src + b * code, code, prior + b * width + j * code);
        }
        for (int i = 0; i < 7; ++i)
            for (int k = 0; k < 2; ++k)
                std::copy_n (rings[4+i].past ((k+1) * dilations[i]), bands * width, write (9 + 2*i + k));
    }
    template<class Read>
    void advance (const float* microphone, Read read) noexcept
    {
        parent = revision;
        revision = nextRevision.fetch_add (1, std::memory_order_relaxed);
        rings[0].push (microphone);
        for (int i = 1; i < 4; ++i) rings[i].push (read (i));
        for (int i = 0; i < 7; ++i) rings[4+i].push (read (9 + 2*i));
    }
};
}
