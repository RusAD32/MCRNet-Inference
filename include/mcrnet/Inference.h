#pragma once
#include "CpuRuntime.h"
#include "HostRateEngine.h"
#include "MCRNetBackend.h"
#include "RoomLearning.h"
#include <filesystem>

namespace mcrnet
{
using Engine = dereverb::HostRateEngine;
using Variant = dereverb::RoomModel;
using Runtime = dereverb::CpuRuntime;
using RoomWeights = dereverb::RoomWeights;
using RoomMonitor = dereverb::RoomMonitor;
using RoomQuality = dereverb::RoomQuality;
using GpuController = dereverb::GpuController;
using GpuProvider = dereverb::GpuProvider;
using dereverb::availableGpuProvider;
using Factory = dereverb::BackendFactory;
using SilenceTail = dereverb::SilenceTail;
using GpuOptions = dereverb::MCRNetGpuOptions;

// Borrowed buffers must remain immutable and alive through engine teardown.
// fromFile owns its bytes. Each factory creates independent channel state.
struct Model
{
    Variant variant;
    std::span<const char> onnx;
    std::string name;
    dereverb::PreviewDimensions previewDimensions {};
    static Model fromFile (Variant, const std::filesystem::path&);
    Model (Variant, std::span<const char>, std::string name = "MCRNet", dereverb::PreviewDimensions = {});
private:
    std::shared_ptr<const std::vector<char>> storage;
};

dereverb::BackendInfo timing (Variant);

// Create a fresh factory per engine. Build off the audio thread.
// The optional controller loads GPU inference asynchronously with CPU fallback.
Factory makeFactory (const Model&, Runtime = dereverb::defaultCpuRuntime, int threads = 1,
                     SilenceTail = {}, std::shared_ptr<GpuController> = {},
                     std::shared_ptr<dereverb::CpuSharing> sharing = {});
// Direct device factory for benchmarks or applications without CPU fallback.
Factory makeDeviceFactory (const Model&, GpuProvider, int threads = 1, SilenceTail = {}, GpuOptions = {});
}
