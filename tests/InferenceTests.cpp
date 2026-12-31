#include <mcrnet/Inference.h>
#include <mcrnet/MCRNetHistory.h>
#include <mcrnet/RoomLearning.h>
#include <array>
#include <cmath>
#include <thread>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace
{
void check (bool ok, const char* message)
{
    if (!ok) throw std::runtime_error (message);
}

using V = mcrnet::Variant;
void testRoomProgress()
{
    using namespace dereverb;
    RealFFT fft (3072);
    std::array<float, 512> input {};
    for (auto model : { RoomModel::fast, RoomModel::wide, RoomModel::alternate, RoomModel::large })
    {
        RoomMonitor monitor;
        monitor.configure (model, RoomQuality::standard);
        RoomLearning room (&monitor, 0);
        const auto play = [&] (float value, int hops)
        {
            input.fill (value);
            for (int i = 0; i < hops; ++i)
            {
                room.beginHop (input.data(), true, false, true, true);
                room.processFrame (nullptr, nullptr, nullptr, fft);
            }
            return monitor.progress.load();
        };
        check (play (0, 620) == 0 && play (1.e-6f, 130) == 0, "Startup silence counted as room audio");
        const int first = play (0.03f, 95);
        check (first > 0 && first < 30, "First sound inherited silent progress");
        check (play (0, 150) == first, "Progress advanced during a pause");
        check (play (0.01f, 95) > first, "Learning did not resume");
        check (play (0, 380) == 0, "Expired input remained in the progress display");
        room.reset();
        check (play (0, 100) == 0, "Learning advanced after a silent restart");
    }
}

void testLargeHistory()
{
    using dereverb::LargeHistory;
    LargeHistory history;
    constexpr int n = LargeHistory::preview;
    std::vector<float> sample (96 * 448, 0.f);
    std::array<std::vector<float>, 4> inputs;
    for (auto& v : inputs) v.resize (sample.size());
    std::vector<float> scratch (sample.size());
    auto verify = [&] (int t) {
        history.prepare ([&] (int i) { return i < 4 ? inputs[i].data() : scratch.data(); });
        for (int i = 0; i < 3; ++i)
            check (inputs[i].front() == std::max (0, t - n), "Wrong Large history alignment");
        constexpr int offsets[] { -192, -64, 8, 40 };
        for (int k = 0; k < 4; ++k)
            for (int band : { 0, 95 })
                check (inputs[3][band * 128 + k * 32] == std::max (0, t - n + offsets[k]),
                       "Wrong sparse context tap");
    };
    for (int t = 1; t <= n + 201; ++t)
    {
        if (t == 1 || t == n || t == n+1 || t == n+201) verify (t);
        std::fill (sample.begin(), sample.end(), float (t));
        history.advance (sample.data(), [&] (int) { return sample.data(); });
    }
    history.reset();
    verify (1);
}

void testSharing (const char* path, mcrnet::Runtime runtime)
{
    using namespace std::chrono_literals;
    using Token = dereverb::CpuSharing;
    const bool ov = runtime == mcrnet::Runtime::openVino;
    const auto model = mcrnet::Model::fromFile (V::wide, path);
    auto a = std::make_shared<Token>(), b = std::make_shared<Token>(), c = std::make_shared<Token>();
    auto reference = mcrnet::makeFactory (model, runtime)();
    auto shared = mcrnet::makeFactory (model, runtime, 1, {}, {}, a)();
    auto second = mcrnet::makeFactory (model, runtime, 1, {}, {}, b)();
    check (!a->session.expired() && a->session.lock() == b->session.lock(), "CPU session was not shared");
    auto other = mcrnet::makeFactory (model, runtime, 2, {}, {}, c)();
    check (a->session.lock() != c->session.lock(), "Incompatible CPU thread counts shared a session");
    int n = 0;
    auto compare = [&] {
        std::array<float, 512> input{}, expected{}, output{};
        for (int j = 0; j < 42; ++j) {
            for (float& sample : input) sample = 0.1f * std::sin (0.03f * float (++n));
            reference->processHop (input.data(), expected.data());
            shared->processHop (input.data(), output.data());
            for (size_t i = 0; i < output.size(); ++i)
                check (std::abs (expected[i] - output[i]) < 2e-5f, "Shared CPU changed the streaming output");
        }
    };
    {
        std::jthread simultaneous ([&] {
            std::array<float, 512> x{}, y{};
            x[100] = 0.25f;
            for (int j = 0; j < 64; ++j) second->processHop (x.data(), y.data());
        });
        compare();
    }
    if (ov && std::thread::hardware_concurrency() >= 4) {
        auto wait = [&](int expected) {
            for (int i = 0; i < 200 && a->streams.load() != expected && !a->resizeFailed.load(); ++i)
                std::this_thread::sleep_for (25ms);
            check (a->streams.load() == expected && !a->resizeFailed.load(), "Wrong OpenVINO stream count");
            std::cout << "OpenVINO streams " << expected << std::endl;
            compare();
        };
        wait (2);
        auto d = std::make_shared<Token>();
        a->markActive();
        auto stereo = mcrnet::makeFactory (model, runtime, 1, {}, {}, d);
        auto left = stereo(), right = stereo();
        for (int i = 0; i < 14; ++i) {
            a->markActive();
            std::this_thread::sleep_for (100ms);
            check (a->streams.load() == 2, "Resized while playing");
        }
        wait (4);
        if (std::thread::hardware_concurrency() >= 8) {
            std::vector<std::unique_ptr<dereverb::EnhancementBackend>> extra;
            for (int i = 0; i < 6; ++i)
                extra.push_back (mcrnet::makeFactory (model, runtime, 1, {}, {}, std::make_shared<Token>())());
            wait (8);
        }
        second.reset();
        wait (2); // One stereo and one mono instance.
    }
    second.reset();
    if (ov) {
        for (int i = 0; i < 200 && a->streams.load() != 1; ++i) std::this_thread::sleep_for (25ms);
        check (a->streams.load() == 1, "Failed to downsize to one stream");
    }
    compare();
    shared.reset();
    check (a->session.expired(), "Idle session was retained after last engine teardown");
    std::cout << "PASS CPU sharing and continuity " << dereverb::cpuRuntimeName (runtime) << std::endl;
}
void render (V variant, const char* path, mcrnet::Runtime runtime)
{
    // Destroy the file handle and Model before processing.
    auto factory = mcrnet::makeFactory (mcrnet::Model::fromFile (variant, path), runtime);
    constexpr int block = 1024;
    mcrnet::Engine engine (std::move (factory), 1, 48000, true, block, 0, true);
    const auto description = mcrnet::timing (variant);
    check (engine.latencySamples() == description.intrinsicLatency + description.hopSize, "Wrong delay");
    std::array<float, block> buffer;
    float* channel = buffer.data();
    double energy = 0;
    for (int n = 0; n < engine.latencySamples() + 24000; n += block)
    {
        for (int i = 0; i < block; ++i) buffer[i] = 0.1f * std::sin (0.03f * float (i + n));
        engine.process (&channel, block, 1.f, 1.f, true);
        if (engine.hasFailed()) throw std::runtime_error (engine.error());
        for (float sample : buffer) energy += sample * sample;
    }
    check (std::isfinite (energy) && energy > 0, "Invalid or silent output");
    std::cout << path << " delay " << engine.latencySamples() << " samples\n";
}
}

int main (int argc, char** argv)
{
    try
    {
        bool rejected = false;
        try { mcrnet::Model empty (V::wide, {}); }
        catch (const std::invalid_argument&) { rejected = true; }
        check (rejected, "Accepted empty model");
        testLargeHistory();
        testRoomProgress();
        const std::array variants { V::fast, V::wide, V::alternate, V::large };
        const std::array expected { 4096, 8192, 8192, dereverb::LargeHistory::preview == 94 ? 51200 : 84992 };
        for (size_t i = 0; i < variants.size(); ++i)
        {
            const auto info = mcrnet::timing (variants[i]);
            check (info.sampleRate == 48000 && info.hopSize == 512, "Wrong stream format");
            check (info.intrinsicLatency + info.hopSize == expected[i], "Unexpected model delay");
        }
        check (argc == 1 || argc == 5, "Pass four ONNX files in fast, wide, alternate, large order");
        if (argc == 5) {
            testSharing (argv[2], mcrnet::Runtime::onnxRuntime);
            if (dereverb::hasOpenVinoCpu) testSharing (argv[2], mcrnet::Runtime::openVino);
        }
        if (argc == 5)
            for (size_t i = 0; i < variants.size(); ++i)
            {
                render (variants[i], argv[i + 1], mcrnet::Runtime::onnxRuntime);
                if (dereverb::hasOpenVinoCpu) render (variants[i], argv[i + 1], mcrnet::Runtime::openVino);
            }
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
