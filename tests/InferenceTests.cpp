#include <mcrnet/Inference.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
void check (bool ok, const char* message)
{
    if (!ok) throw std::runtime_error (message);
}

using V = mcrnet::Variant;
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
        const std::array variants { V::fast, V::wide, V::alternate, V::large };
        const std::array expected { 4096, 8192, 8192, 84992 };
        for (size_t i = 0; i < variants.size(); ++i)
        {
            const auto info = mcrnet::timing (variants[i]);
            check (info.sampleRate == 48000 && info.hopSize == 512, "Wrong stream format");
            check (info.intrinsicLatency + info.hopSize == expected[i], "Unexpected model delay");
        }
        check (argc == 1 || argc == 5, "Pass four ONNX files in fast, wide, alternate, large order");
        if (argc == 5)
            for (size_t i = 0; i < variants.size(); ++i)
            {
                render (variants[i], argv[i + 1], mcrnet::Runtime::onnxRuntime);
                if (dereverb::hasOpenVinoCpu) render (variants[i], argv[i + 1], mcrnet::Runtime::openVino);
            }
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
