#include "mcrnet/Inference.h"
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace dereverb
{
int defaultInferenceThreads() noexcept
{
#ifdef DEREVERB_INFERENCE_THREADS
    return DEREVERB_INFERENCE_THREADS;
#else
    return 1;
#endif
}
}

namespace mcrnet
{
namespace
{
using dereverb::SpectrumLayout;
struct Shape { int hidden; SpectrumLayout layout; };

Shape shape (Variant variant)
{
    switch (variant)
    {
        case Variant::wide:      return {128, SpectrumLayout::lookaheadMel};
        case Variant::alternate: return {144, SpectrumLayout::lookaheadMel};
        case Variant::fast:      return {48, SpectrumLayout::compactPreview};
        case Variant::large:     return {448, SpectrumLayout::largeJoint};
    }
    throw std::invalid_argument ("Unknown MCRNet variant");
}
}

dereverb::BackendInfo timing (Variant variant)
{
    return dereverb::mcrnetTiming (shape (variant).layout, 512);
}

Model::Model (Variant v, std::span<const char> data, std::string label, dereverb::PreviewDimensions dims)
    : variant (v), onnx (data), name (std::move (label)), previewDimensions (dims)
{
    if (onnx.empty()) throw std::invalid_argument ("Empty MCRNet model");
}

Model Model::fromFile (Variant variant, const std::filesystem::path& path)
{
    std::ifstream input (path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size <= 0) throw std::runtime_error ("Missing or empty MCRNet model");
    auto bytes = std::make_shared<std::vector<char>> (static_cast<size_t> (size));
    if (!input.seekg (0).read (bytes->data(), size))
        throw std::runtime_error ("Could not read MCRNet model");
    Model result (variant, *bytes, path.filename().string());
    result.storage = std::move (bytes);
    return result;
}

Factory makeDeviceFactory (const Model& model, GpuProvider provider, int threads, SilenceTail tail, GpuOptions options)
{
    if (provider == GpuProvider::none)
        throw std::invalid_argument ("Unsupported GPU provider for MCRNet");
    if (const auto* graph = std::getenv ("DEREVERB_GPU_GRAPHS"))
        options.cudaGraph = std::string_view (graph) == "1";
    if (const auto* blocking = std::getenv ("DEREVERB_CUDA_BLOCKING_WAIT"))
        options.cudaBlockingWait = options.cudaBlockingWait && std::string_view (blocking) != "0";
    const auto [hidden, layout] = shape (model.variant);
    const auto label = model.name + " (" + gpuProviderName (provider) + ")";
    const auto create = [&] (GpuOptions config)
    {
        return dereverb::makeMCRNetFactory (model.onnx.data(), model.onnx.size(), false, label.c_str(), 512,
            hidden, threads, tail, provider, std::make_shared<Model> (model), std::move (config), layout);
    };
    const auto* full = std::getenv ("DEREVERB_GPU_FULL_PREVIEW");
    if ((provider != GpuProvider::cuda || !options.residentState) && layout == SpectrumLayout::lookaheadMel
        && model.previewDimensions.front() && !(full && std::string_view (full) == "1"))
    {
        // A provider may reject the empty tail of a single-row Slice. Keep
        // the original eight-row graph as a compatibility fallback.
        auto reduced = options;
        reduced.previewDimensions = model.previewDimensions;
        try { return create (reduced); }
        catch (const std::exception&) {}
    }
#if defined(__linux__)
    if (provider == GpuProvider::cuda && options.cudaBlockingWait && options.residentState &&
        !std::getenv ("DEREVERB_GPU_GRAPHS"))
    {
        auto graph = options;
        graph.cudaGraph = true;
        try { return create (graph); }
        catch (const std::exception&) {} // Retry eager execution on older drivers.
    }
#endif
    return create (std::move (options));
}

Factory makeFactory (const Model& model, Runtime runtime, int threads, SilenceTail tail,
                     std::shared_ptr<GpuController> gpu, std::shared_ptr<dereverb::CpuSharing> sharing)
{
    const auto [hidden, layout] = shape (model.variant);
    // Both CPU state transfers and GPU session sharing key on the byte
    // address. Keep file storage alive even when the caller supplied a
    // temporary Model and the original factory has already been destroyed.
    auto owner = std::make_shared<Model> (model);
    auto cpu = dereverb::makeMCRNetFactory (model.onnx.data(), model.onnx.size(),
        supportedRuntime (runtime) == Runtime::openVino, model.name.c_str(), 512, hidden,
        threads, tail, GpuProvider::none, std::move(owner), {}, layout, std::move(sharing));
    if (!gpu || gpu->provider == GpuProvider::none) return cpu;

    // Stereo channels run sequentially on one controller. Share the heavy
    // CUDA graph only within that engine, with separate recurrent histories.
    std::shared_ptr<Factory> stereoGraph;
#if defined(__linux__)
    if (gpu->provider == GpuProvider::cuda && model.variant == Variant::large &&
        !std::getenv ("DEREVERB_GPU_GRAPHS") && !std::getenv ("DEREVERB_CUDA_BLOCKING_WAIT"))
        stereoGraph = std::make_shared<Factory>();
#endif
    return [cpu = std::move (cpu), model, gpu, tail, stereoGraph]
    {
        auto device = [model, provider = gpu->provider, tail, stereoGraph]
        {
            // Accessed only by the controller's single loader thread.
            if (!stereoGraph) return makeDeviceFactory (model, provider, 0, tail)();
            if (!*stereoGraph) *stereoGraph = makeDeviceFactory (model, provider, 0, tail);
            return (*stereoGraph)();
        };
        return makeGpuSwitchingBackend (cpu(), std::move (device), gpu);
    };
}
}
