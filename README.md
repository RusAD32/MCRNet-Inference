# MCRNet Inference

C++20 library for mono and stereo streaming dereverberation. It runs exported
48 kHz MCRNet graphs and handles sample-rate conversion, delay compensation,
CPU and GPU inference, dual-mono processing, and optional per-channel room
learning. It has no JUCE, Python, training, or plug-in build dependency.
Applications supply model bytes and any learned room filters.

## Build and test

Use CMake 3.22 or later, a C++20 compiler and native SDKs. The tested SDKs
are ONNX Runtime 1.31.0, OpenVINO 2026.4.1 on Linux and Windows, and
r8brain-free-src 7.4 at 26f847bf05853fa9e69a90c088c51a2ee46f3c97.
Choose an ONNX Runtime package with the intended execution provider. On
macOS omit OPENVINO_ROOT. The resampler uses the PFFFT sources in r8brain.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DOPENVINO_ROOT=/path/to/openvino \
  -DMCRNET_R8BRAIN_ROOT=/path/to/r8brain-free-src
cmake --build build
ctest --test-dir build --output-on-failure
# Optional end-to-end file loading and processing on each CPU runtime
build/MCRNetInferenceTests fast.onnx wide.onnx alternate.onnx large.onnx
```

The ONNX SDK root contains include/ and lib/. The OpenVINO root contains
cmake/OpenVINOConfig.cmake. A parent CMake project can supply the existing
targets `onnxruntime` and `openvino::runtime` instead. Set the SDK paths
above, then link the static library.

```cmake
add_subdirectory(path/to/MCRNet-Inference)
target_link_libraries(my_app PRIVATE mcrnet::inference)
```

Deploy the runtime libraries and provider dependencies with the application.
No weights or third-party SDK binaries are distributed here. Keep their
respective licenses and notices with any redistribution.

## Using the engine

```cpp
#include <mcrnet/Inference.h>

auto model = mcrnet::Model::fromFile(mcrnet::Variant::wide, "wide.onnx");
auto create = mcrnet::makeFactory(model, mcrnet::Runtime::onnxRuntime, 1);
mcrnet::Engine engine(create, 2, 48000.0, true, 1024, 0, true);
const int delay = engine.latencySamples();

// Inside the audio callback, supply one writable float array per channel.
// engine.process(channels, sampleCount, 1.0f, 1.0f, false);
```

Construct one engine and factory per independent stream outside the audio
callback. The constructor arguments following the sample rate are worker
enable, maximum host block in samples, minimum scheduling reserve in ms and
synchronous processing. For offline rendering pass true as the last argument
of the five-argument process call. Feed zeros to flush the delay at the end,
align by latencySamples(), and check hasFailed() and error() off the audio thread.

For embedded bytes, construct `mcrnet::Model{variant, std::span<const char>{data, bytes}}`.
Keep the borrowed memory immutable through engine teardown. The file loader
owns its storage. Pick the matching streaming export, including recurrent
state and history ports. Training checkpoints cannot be loaded directly.

| Variant | Band / global units | Synchronous delay at 48 kHz |
|---|---:|---:|
| fast | 48 / 128 | 4,096 samples |
| wide | 128 / 384 | 8,192 samples |
| alternate | 144 / 256 | 8,192 samples |
| large | 448 / 1,024 | 84,992 samples |

To enable GPU switching, create a shared GpuController with
availableGpuProvider(), pass it as the fifth argument of makeFactory and
call setEnabled(true). Use one controller per engine. The CPU handles startup
and device failure. The thread count controls CPU inference.

For room learning, keep a separate RoomMonitor alive for each instance.
Call configure(variant, quality) before constructing the engine, pass its
address as the final constructor argument and call setRoomLearning(true).
All four variants support a monitor. Fast uses two hops of preview, Wide
and Alternate use eight, and Large uses 48 for its filter. Standard needs
no extra weights. Light uses the broad blob. Full uses delay for Fast and
both Wide variants and adaptive for Large.
Pass the raw filter bytes as RoomWeights to the monitor and keep them alive.
Use save() and restore() to persist the profile with a project.

The public entry point is [Inference.h](include/mcrnet/Inference.h).
Low-level interfaces retain their original dereverb namespace and existing
DEREVERB_* diagnostic environment variables for compatibility.
