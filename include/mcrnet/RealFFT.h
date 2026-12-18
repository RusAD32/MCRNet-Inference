#pragma once
#include <pffft.h>
// The pinned float header predates the shared-enum guard in its double sibling.
#ifndef PFFFT_COMMON_ENUMS
#define PFFFT_COMMON_ENUMS
#endif
#include <pffft_double.h>
#include <algorithm>
#include <memory>
#include <new>
#include <stdexcept>

namespace dereverb
{
namespace detail
{
template <typename T> struct Pffft;
template <> struct Pffft<float>
{
    using Setup = PFFFT_Setup;
    static Setup* create (int n) { return pffft_new_setup (n, PFFFT_REAL); }
    static void destroy (Setup* p) { pffft_destroy_setup (p); }
    static void transform (Setup* p, const float* in, float* out, float* work, pffft_direction_t d)
    { pffft_transform_ordered (p, in, out, work, d); }
};
template <> struct Pffft<double>
{
    using Setup = PFFFTD_Setup;
    static Setup* create (int n) { return pffftd_new_setup (n, PFFFT_REAL); }
    static void destroy (Setup* p) { pffftd_destroy_setup (p); }
    static void transform (Setup* p, const double* in, double* out, double* work, pffft_direction_t d)
    { pffftd_transform_ordered (p, in, out, work, d); }
};
}
// Unnormalized real FFT: inverse(forward(x)) == size*x. External buffers may
// be unaligned. All aligned storage and scratch are allocated at construction.
// A plan/buffer set belongs to one stream; it is not shared between threads.
template <typename T> class BasicRealFFT
{
    using Api = detail::Pffft<T>;
    struct SetupDelete { void operator() (typename Api::Setup* p) const { Api::destroy (p); } };
    struct BufferDelete { void operator() (T* p) const { pffft_aligned_free (p); } };
    static std::unique_ptr<T, BufferDelete> allocate (int n)
    {
        auto* p = static_cast<T*> (pffft_aligned_malloc (sizeof(T) * static_cast<std::size_t> (n)));
        if (! p) throw std::bad_alloc();
        return std::unique_ptr<T, BufferDelete> (p);
    }
public:
    struct Complex { T r, i; };
    explicit BasicRealFFT (int size) : n (size), setup (Api::create (size)),
        time (allocate (size)), packed (allocate (size)), scratch (allocate (size))
    {
        if (! setup) throw std::runtime_error ("Unsupported PFFFT size");
    }
    void forward (const T* input, Complex* output)
    {
        std::copy_n (input, n, time.get());
        Api::transform (setup.get(), time.get(), packed.get(), scratch.get(), PFFFT_FORWARD);
        output[0] = { packed.get()[0], T{} };
        for (int k = 1; k < n/2; ++k) output[k] = { packed.get()[2*k], packed.get()[2*k+1] };
        output[n/2] = { packed.get()[1], T{} }; // PFFFT packs Nyquist beside DC.
    }
    void inverse (const Complex* input, T* output)
    {
        packed.get()[0] = input[0].r;
        packed.get()[1] = input[n/2].r;
        for (int k = 1; k < n/2; ++k) { packed.get()[2*k] = input[k].r; packed.get()[2*k+1] = input[k].i; }
        Api::transform (setup.get(), packed.get(), time.get(), scratch.get(), PFFFT_BACKWARD);
        std::copy_n (time.get(), n, output);
    }
private:
    const int n;
    std::unique_ptr<typename Api::Setup, SetupDelete> setup;
    std::unique_ptr<T, BufferDelete> time, packed, scratch;
};
using RealFFT = BasicRealFFT<float>;
using RealFFTDouble = BasicRealFFT<double>;
}
