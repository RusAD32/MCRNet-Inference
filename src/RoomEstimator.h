#pragma once
#include "RealFFT.h"
#include <memory>

namespace dereverb
{
// One independent trained response estimator per stream. Processing runs on
// the fit thread except for committing or copying a completed history.
struct RoomWeights;
class RoomEstimator
{
public:
    using Complex = RealFFT::Complex;
    enum class Kind { broad = 2, delay, adaptive };
    virtual ~RoomEstimator() = default;
    virtual void capture (int frame, const Complex* wet, const Complex* neural) noexcept = 0;
    virtual void evaluate (const Complex* response, const double* total, int earlier,
                           const float* wet, const float* neural, float* impulse,
                           RealFFT& fft, const float* window, const float* taper) noexcept = 0;
    // Each refresh advances by three analysis frames. Keep four older groups.
    virtual void commit() noexcept = 0;
    virtual void copyHistory (const RoomEstimator& source, bool pending) noexcept = 0;
};

std::unique_ptr<RoomEstimator> makeRoomEstimator (RoomEstimator::Kind, int future, const RoomWeights&);
}
