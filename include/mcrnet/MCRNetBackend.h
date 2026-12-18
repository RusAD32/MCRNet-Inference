#pragma once
#include "EnhancementBackend.h"
#include "GpuInference.h"
namespace dereverb {
struct TcnStreamIdentity {const void* data=nullptr;std::size_t bytes=0;};
struct TcnGpuOptions {bool residentState=true;bool cudaGraph=false;bool preparedCoreML=true;bool shareCoreMLSession=false;std::string engineCachePath;std::string cachePrefix;bool cudaBlockingWait=true;};
enum class SpectrumLayout { memoryTcn, plainTcn, mel, lookaheadMel, compactPreview, largeJoint };
// Describe a model without loading its weights or creating a session.
BackendInfo newTcnTiming(SpectrumLayout, int modelHop);
// GPU resources are shared using the immutable embedded model address as identity.
// Keep model bytes and their address stable for the lifetime of these factories.
BackendFactory makeNewTcnFactory(const void* data, std::size_t bytes, bool openvino,
                                      const char* label, int modelHop, int hidden, int threads=0, SilenceTail tail={},
                                      GpuProvider gpu=GpuProvider::none,TcnStreamIdentity identity={},TcnGpuOptions options={},
                                      SpectrumLayout layout=SpectrumLayout::memoryTcn);
}
