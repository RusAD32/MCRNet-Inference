// Compile only this translation unit for AVX2/FMA. The generic factory checks
// the CPU before entering it. The audio callback is compiled with normal flags.
#define DEREVERB_ROOM_VECTOR 1
#include "RoomEstimatorImpl.h"

namespace dereverb
{
std::unique_ptr<RoomEstimator> makeAvxRoomEstimator (int kind, const float* data, int count, int future)
{
    return std::make_unique<Worker> (kind, data, count, future);
}
}
