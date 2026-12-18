#pragma once

namespace dereverb
{
// The CPU implementation is independent of the optional GPU provider. Both
// CPU paths consume the same embedded ONNX bytes and have identical timing.
enum class CpuRuntime { openVino, onnxRuntime };

#if defined(__APPLE__)
inline constexpr bool hasOpenVinoCpu = false;
#else
inline constexpr bool hasOpenVinoCpu = true;
#endif

inline constexpr CpuRuntime defaultCpuRuntime = hasOpenVinoCpu ? CpuRuntime::openVino
                                                              : CpuRuntime::onnxRuntime;

inline constexpr CpuRuntime supportedRuntime (CpuRuntime runtime) noexcept
{
    return hasOpenVinoCpu && runtime == CpuRuntime::openVino ? CpuRuntime::openVino
                                                            : CpuRuntime::onnxRuntime;
}

inline constexpr const char* cpuRuntimeName (CpuRuntime runtime) noexcept
{
    return runtime == CpuRuntime::openVino ? "OpenVINO" : "ONNX Runtime";
}
}
