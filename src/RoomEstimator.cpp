#include "RoomEstimator.h"
#include <stdexcept>
#if DEREVERB_HAVE_ROOM_AVX && defined(_MSC_VER)
#include <intrin.h>
#endif

#include "RoomLearning.h"
#include "RoomEstimatorImpl.h"

namespace dereverb
{
#if DEREVERB_HAVE_ROOM_AVX
std::unique_ptr<RoomEstimator> makeAvxRoomEstimator (int, const float*, int, int);
static bool canUseRoomAvx() noexcept
{
#if defined(_MSC_VER)
    int info[4] {};
    __cpuid (info, 0);
    if (info[0] < 7) return false;
    __cpuidex (info, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((info[2] & required) != required || (_xgetbv (0) & 6) != 6) return false;
    __cpuidex (info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma");
#endif
}
#endif

std::unique_ptr<RoomEstimator> makeRoomEstimator (RoomEstimator::Kind kind, bool large, const RoomWeights& blobs)
{
    const auto create = [kind, large] (std::span<const char> blob, int count) -> std::unique_ptr<RoomEstimator>
    {
        if (blob.size() != size_t (count) * sizeof (float)) throw std::runtime_error ("Invalid room filter weights");
        std::vector<float> weights (static_cast<size_t> (count));
        std::memcpy (weights.data(), blob.data(), blob.size());
#if DEREVERB_HAVE_ROOM_AVX
        if (canUseRoomAvx())
            return makeAvxRoomEstimator (int (kind), weights.data(), count, large ? 24576 : 4096);
#endif
        return std::make_unique<Worker> (int (kind), weights.data(), count, large ? 24576 : 4096);
    };
    switch (kind)
    {
        case RoomEstimator::Kind::broad: return create (blobs.broad, 26274);
        case RoomEstimator::Kind::delay: return create (blobs.delay, 30776);
        case RoomEstimator::Kind::adaptive: return create (blobs.adaptive, 31700);
    }
    throw std::runtime_error ("Unavailable room filter");
}
}
