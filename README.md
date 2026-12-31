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

The 96-band Large graph and its history must use the same preview. The
default remains 160 hops. Build with `-DMCRNET_LARGE_PREVIEW_HOPS=94`
only for a matching 94-hop export. This also selects the 80-hop microphone
comparison for the adaptive room filter. Its FIR preview stays at 48 hops.
The host delay including one hop of buffering is 51,200 samples at 48 kHz
for that model and 84,992 samples for the original. This setting does
not support the 128-band V2 model.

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
| large, 94 hops | 448 / 1,024 | 51,200 samples |
| large, 160 hops | 448 / 1,024 | 84,992 samples |

To enable GPU switching, create a shared GpuController with
availableGpuProvider(), pass it as the fifth argument of makeFactory and
call setEnabled(true). Use one controller per engine. The CPU handles startup
and device failure. The thread count controls CPU inference.

For Wide and Alternate, the optional fourth argument to the `Model`
constructor describes an eight-hop preview implemented by three shift
queues. Pass the six sequence-dimension offsets **only** for an export
verified to read the oldest row and append one new row in each queue.
The DeReverb build selects these by file SHA-256. Other exports and
`Model::fromFile` use the full graph by default.

When host tensors are used for device inference, the loader can then
request just one row in each direction and maintain the rest per channel.
It retries the full graph if setup fails. Set `DEREVERB_GPU_FULL_PREVIEW=1`
to compare against that path. The default CPU and resident CUDA paths
use the original model bytes.

For optional CPU model sharing, pass a fresh
`std::make_shared<dereverb::CpuSharing>()` as the sixth argument of
`makeFactory` for each engine. Reuse the same immutable model bytes across
factories. The cache matches their address, layout, runtime and thread count.
Separate loads from disk have separate addresses. Keep borrowed bytes alive
through teardown of the whole group. Channels retain private state and bindings.

For shared OpenVINO engines, call `sharing->markActive()` on every callback
during playback, live input, recording, rendering and tail processing. A
background worker checks for a second of inactivity before resizing the
stream count. Each stream requests the configured number of CPU threads.
Read `sharing->streams` and `sharing->resizeFailed` for diagnostics. Shared
ONNX Runtime engines use one session per compatible group. GPU providers
retain their existing policies.

For room learning, keep a separate RoomMonitor alive for each instance.
Call configure(variant, quality) before constructing the engine, pass its
address as the final constructor argument and call setRoomLearning(true).
All four variants support a monitor. Fast uses two hops of preview, Wide
and Alternate use eight, and Large uses 48 for its filter. Standard needs
no extra weights. Light uses the broad blob. Full uses delay for Fast and
both Wide variants and adaptive for Large.
Pass the raw filter bytes as RoomWeights to the monitor and keep them alive.
The optional `wideDelay` and `alternateDelay` spans override `delay` for
Full mode on their respective variants. Fast Full still uses `delay`.
The progress display counts input hops at or above −90 dBFS RMS. Short
pauses hold the percentage. Four seconds of silence return an unfinished
meter to zero. This display does not control the filter's fit schedule.
Use save() and restore() to persist the profile with a project. Version
the saved state with your model set. A matching state size alone cannot
establish compatibility after changes to the frequency grid or a GRU.

The public entry point is [Inference.h](include/mcrnet/Inference.h).
Low-level interfaces retain their original dereverb namespace and existing
DEREVERB_* diagnostic environment variables for compatibility.
