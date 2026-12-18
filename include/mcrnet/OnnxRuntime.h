#pragma once
#include <onnxruntime_cxx_api.h>
#include <mutex>
#include <stdexcept>

namespace dereverb
{
inline Ort::Env makeOnnxEnvironment (OrtLoggingLevel level, const char* name)
{
#if defined(_WIN32)
    // Initialize explicitly before constructing an Env on a host's existing
    // worker thread. Do not rely on ORT's lazy function-static API pointer.
    static std::once_flag initialized;
    std::call_once (initialized, []
    {
        const auto* api = OrtGetApiBase()->GetApi (ORT_API_VERSION);
        if (api == nullptr)
            throw std::runtime_error ("Incompatible ONNX Runtime API version");
        Ort::InitApi (api);
    });
#endif
    return Ort::Env (level, name);
}
}
