#pragma once
#include "RoomEstimator.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <vector>
#if DEREVERB_ROOM_VECTOR
#include <immintrin.h>
#endif

namespace dereverb
{
namespace
{
// Weights are [tap, input, output], followed by channel biases. Each layer
// owns padded rows so the final SIMD tile needs no allocation or special case.
using Floats = std::vector<float>;
template <int C> struct Block
{
    static constexpr int pad = 32;
    Floats v;
    explicit Block(int n) : v((n + 2 * pad) * C) {}
    float *at(int r = 0) { return v.data() + (pad + r) * C; }
    void border(int n, bool wrap)
    {
        if (wrap)
        {
            std::copy_n(at(n - pad), pad * C, at(-pad));
            std::copy_n(at(), pad * C, at(n));
        }
        else
        {
            std::fill_n(at(-pad), pad * C, 0.f);
            std::fill_n(at(n), pad * C, 0.f);
        }
    }
};
inline void activate(float *t, int n)
{
    for (int i = 0; i < n; ++i)
        t[i] = t[i] / (1.f + std::exp(-t[i]));
}
template <int I, int O, int K = 1, int dilation = 1> struct Conv
{
    alignas(32) float w[K * I * O], bias[O];
    void load(const float *&src)
    {
        std::copy_n(src, K * I * O, w);
        src += K * I * O;
        std::copy_n(src, O, bias);
        src += O;
    }
#if DEREVERB_ROOM_VECTOR
    template <int T, int U> inline void block(const float *x, float *y, int offset) const
    {
        static_assert((K / 2) * dilation + T <= Block<I>::pad);
        __m256 a[T][U];
#pragma GCC unroll 8
        for (int p = 0; p < T; p++)
#pragma GCC unroll 4
            for (int j = 0; j < U; j++)
                a[p][j] = _mm256_loadu_ps(bias + offset + 8 * j);
        for (int k = 0; k < K; k++)
        {
            const float *t = x + (k - K / 2) * dilation * I;
            for (int i = 0; i < I; i++)
            {
                __m256 z[U];
#pragma GCC unroll 4
                for (int j = 0; j < U; j++)
                    z[j] = _mm256_loadu_ps(w + (k * I + i) * O + offset + 8 * j);
#pragma GCC unroll 8
                for (int p = 0; p < T; p++)
                {
                    const __m256 f = _mm256_broadcast_ss(t + p * I + i);
#pragma GCC unroll 4
                    for (int j = 0; j < U; j++)
                        a[p][j] = _mm256_fmadd_ps(z[j], f, a[p][j]);
                }
            }
        }
#pragma GCC unroll 8
        for (int p = 0; p < T; p++)
#pragma GCC unroll 4
            for (int j = 0; j < U; j++)
                _mm256_storeu_ps(y + p * O + offset + 8 * j, a[p][j]);
    }
#endif
    void run(Block<I> &src, Block<O> &dest, int n, bool silu = false, bool wrap = false) const
    {
        if constexpr (K > 1)
            src.border(n, wrap);
        auto *x = src.at();
        auto *y = dest.at();
#if DEREVERB_ROOM_VECTOR
        if constexpr (O == 32 || O == 16 || O == 24)
        {
            // 12 accumulators fit alongside the weights and a broadcast.
            constexpr int U = O == 24 ? 3 : 2, T = 12 / U;
            for (int p = 0; p < n; p += T)
            {
                for (int j = 0; j < O; j += 8 * U)
                    block<T, U>(x + p * I, y + p * O, j);
            }
        }
        else
#endif
        {
            for (int p = 0; p < n; p++)
            {
                float s[O];
                for (int j = 0; j < O; ++j)
                    s[j] = bias[j];
                for (int k = 0; k < K; ++k)
                {
                    auto *t = x + (p + (k - K / 2) * dilation) * I;
                    for (int i = 0; i < I; ++i)
                        for (int j = 0; j < O; ++j)
                            s[j] += w[(k * I + i) * O + j] * t[i];
                }
                for (int j = 0; j < O; ++j)
                    y[p * O + j] = s[j];
            }
        }
        if (silu)
            activate(y, n * O);
    }
};
using FFT = dereverb::RealFFT;
using C = FFT::Complex;
using V = std::vector<C>;
constexpr int M = 65536, B = M / 2 + 1, halfStep = M / 4;
constexpr int A = 192000, Future = 24576, Past = 16384, Support = Future + 1 + Past;
constexpr int Coarse = 1025;
inline float energy(C x)
{
    return x.r * x.r + x.i * x.i;
}
inline C cross(C a, C b)
{
    return {a.r * b.r + a.i * b.i, a.i * b.r - a.r * b.i};
}
inline C multiply(C a, C b)
{
    return {a.r * b.r - a.i * b.i, a.i * b.r + a.r * b.i};
}
inline C scale(C a, float s)
{
    return {a.r * s, a.i * s};
}
inline float clamp(float x, float limit)
{
    return std::clamp(x, -limit, limit);
}
struct Frame
{
    V x = V(B), y = V(B);
};
using Frames = std::array<Frame, 20>;
// Adaptive (Large Full only). Evaluate the provisional response on the last
// four seconds. Project its quiet-region and speech residuals back to the
// frequency axis for the final correction. All buffers are private to the fit.
struct Quiet
{
    static constexpr int F = 1024, H = F / 4, D = F - H, K = F / 2 + 1;
    static constexpr int T = (A + 2 * D - F) / H + 1, Samples = T * K, Large = 262144;
    FFT fft{F}, large{Large};
    Conv<12, 16> layer;
    Conv<16, 2> gates;
    Conv<4, 32, 5> extra;
    Conv<4, 2> skip;
    Block<2> addition{B};
    Block<4> variations{B};
    Block<12> input{K};
    Block<16> hidden{K};
    Block<2> output{K};
    Floats time = Floats(Large), first = Floats(Large);
    V a = V(Large / 2 + 1), b = V(Large / 2 + 1);
    Floats taper = Floats(A), win = Floats(F), p = Floats(F);
    V z = V(Samples), y = V(Samples), x = V(Samples);
    V g = V(K), v = V(K);
    Floats err0 = Floats(A + 2 * D), err1 = Floats(A + 2 * D);
    Floats zz = Floats(Samples), yy = Floats(Samples), zmean = Floats(Samples), ymean = Floats(Samples);
    Floats band = Floats(K), frame = Floats(T);
    Quiet(const float *&src)
    {
        layer.load(src);
        gates.load(src);
        extra.load(src);
        skip.load(src);
        for (int j = 0; j < F; j++)
            win[j] = float(std::sin(std::numbers::pi * j / F));
        for (int j = 0; j < A; j++)
            taper[j] = std::min(1.f, std::min(j, A - 1 - j) / 7199.f);
    }
    void analyze(const float *w, C *spec)
    {
        for (int t = 0; t < T; t++)
        {
            const int start = t * H - D;
            if (start < 0 || start + F > A)
                std::fill(p.begin(), p.end(), 0.f);
            for (int j = std::max(0, -start); j < std::min(F, A - start); j++)
                p[j] = w[start + j] * win[j];
            fft.forward(p.data(), spec + t * K);
        }
    }
    void local(const Floats &e, Floats &result)
    {
        double sums[K] = {};
        for (int t = 0; t < 8; t++)
            for (int j = 0; j < K; j++)
                sums[j] += e[t * K + j];
        for (int t = 0; t < T; t++)
        {
            int left = std::max(0, t - 8), right = std::min(T, t + 9);
            if (t + 8 < T)
                for (int j = 0; j < K; j++)
                    sums[j] += e[(t + 8) * K + j];
            if (t >= 9)
                for (int j = 0; j < K; j++)
                    sums[j] -= e[(t - 9) * K + j];
            for (int j = 0; j < K; j++)
                result[t * K + j] = std::max(0.f, float(sums[j] / (right - left)));
        }
    }
    void add_frame(C *u, float *w)
    {
        fft.inverse(u, p.data());
        for (int j = 0; j < F; j++)
            w[j] += p[j] * win[j] * (.5f / F);
    }
    void tf()
    {
        float peak = 0.f;
        std::fill_n(band.data(), K, 0.f);
        for (int t = 0; t < T; t++)
        {
            float sum = 0.f;
            for (int j = 0; j < K; j++)
            {
                int k = t * K + j;
                zz[k] = energy(z[k]);
                yy[k] = energy(y[k]);
                peak = std::max(peak, yy[k]);
                sum += yy[k];
                band[j] += yy[k] * (1.f / T);
            }
            frame[t] = sum / K;
        }
        local(zz, zmean);
        local(yy, ymean);
        const float eps = std::max(1.e-14f, peak * 1.e-6f);
        std::fill(err0.begin(), err0.end(), 0.f);
        std::fill(err1.begin(), err1.end(), 0.f);
        for (int t = 0; t < T; t++)
        {
            auto logp = [eps](float m) { return .25f * std::log(m + eps); };
            const float m = logp(frame[t]);
            for (int j = 0; j < K; j++)
            {
                const int k = t * K + j;
                const auto zn = zz[k] + eps, yn = yy[k] + eps, xn = energy(x[k]) + eps;
                const C u = scale(cross(z[k], y[k]), 1.f / std::sqrt(zn * yn));
                const C w = scale(cross(z[k], x[k]), 1.f / std::sqrt(zn * xn));
                auto *f = input.at(j);
                const float fz = logp(zz[k]), fy = logp(yy[k]);
                f[0] = zz[k] / (zn + 4.f * yy[k]) - .5f;
                f[1] = band[j] / (band[j] + 3.f * yy[k] + eps) - .5f;
                f[2] = fy - fz;
                f[3] = fy - .25f * std::log(xn);
                f[4] = fy - logp(ymean[k]);
                f[5] = logp(t >= 10 ? ymean[k - 10 * K] : 0.f) - logp(t + 10 < T ? ymean[k + 10 * K] : 0.f);
                f[6] = fz - logp(zmean[k]);
                f[7] = u.r;
                f[8] = u.i;
                f[9] = w.r;
                f[10] = w.i;
                f[11] = fy - m;
            }
            for (int j = 0; j < K * 12; ++j)
                input.at()[j] = clamp(input.at()[j], 3.f);
            layer.run(input, hidden, K, true);
            gates.run(hidden, output, K);
            for (int j = 0; j < K; j++)
            {
                const int k = t * K + j;
                const float q = (input.at(j)[1] + .5f) * (1.f + .95f * std::tanh(output.at(j)[0]));
                const float c = (input.at(j)[0] + .5f) * (1.f + .95f * std::tanh(output.at(j)[1]));
                g[j] = scale(z[k], q);
                v[j] = scale({z[k].r - y[k].r, z[k].i - y[k].i}, c);
            }
            add_frame(g.data(), err0.data() + t * H);
            add_frame(v.data(), err1.data() + t * H);
        }
    }
    void project(int offset, const float *signal, FFT &fit, const Frames &spectra, const Floats &den,
                 const Floats &limit, const float *window)
    {
        std::fill_n(a.data(), B, C{});
        for (int k = 0; k < 8; k++)
        {
            const auto &X = spectra[k + 12].x;
            const int start = halfStep * k;
            for (int j = 0; j < M; j++)
                time[j] = signal[j + start] * taper[j + start] * window[j];
            fit.forward(time.data(), b.data());
            for (int j = 0; j < B; j++)
            {
                C p = cross(b[j], X[j]);
                a[j].r += p.r;
                a[j].i += p.i;
            }
        }
        float floor = std::max(1.e-16f, 1.e-7f * (*std::max_element(den.begin(), den.end())));
        for (int j = 0; j < B; j++)
        {
            float inv = 1.f / ((den[j] + floor) * std::max(.005f, limit[j] / .55f));
            variations.at(j)[offset] = clamp(a[j].r * inv, 2.f);
            variations.at(j)[offset + 1] = clamp(a[j].i * inv, 2.f);
        }
    }
    void calculate(const float *wet, const float *neural, const float *ir, FFT &fit, const Frames &spectra,
                   const Floats &den, const Floats &limit, const float *window, Block<32> &main, Block<32> &spare)
    {
        std::copy_n(wet, A, time.data());
        std::fill(time.begin() + A, time.end(), 0.f);
        large.forward(time.data(), a.data());
        std::copy_n(ir, Support, time.data());
        std::fill(time.begin() + Support, time.end(), 0.f);
        large.forward(time.data(), b.data());
        for (int j = 0; j < Large / 2 + 1; j++)
            a[j] = scale(multiply(a[j], b[j]), 1.f / Large);
        large.inverse(a.data(), first.data());
        analyze(first.data() + Future, z.data());
        analyze(neural, y.data());
        analyze(wet, x.data());
        tf();
        project(0, err0.data() + D, fit, spectra, den, limit, window);
        project(2, err1.data() + D, fit, spectra, den, limit, window);
        extra.run(variations, spare, B);
        skip.run(variations, addition, B);
        for (int j = 0; j < B * 32; j++)
            main.at()[j] += spare.at()[j];
    }
};

// Estimate complex corrections on the full frequency grid, a coarse grid,
// and (except in Light) the circular impulse-delay grid. Input frames 0..11
// are committed history. The fit thread writes only to frames 12..19.
struct Worker final : RoomEstimator
{
    const int kind, preview;
    Frames spectra;
    Floats xx = Floats(B), yy = Floats(B), peakY = Floats(B), kx = Floats(B);
    Floats curX = Floats(B), x0 = Floats(B), x1 = Floats(B), limit = Floats(B);
    V c0 = V(B), c1 = V(B);
    Block<14> full{B}, coarse{Coarse};
    Block<32> m1{B}, m2{B}, q1{Coarse}, q2{Coarse};
    Block<2> output{B};
    Conv<14, 32, 5> in, wide0;
    Conv<32, 32, 5, 3> mid, wide1;
    Conv<32, 32, 5, 9> end, wide2;
    Conv<32, 32> wide3;
    Conv<32, 2> out;
    Conv<18, 24, 5> lag0;
    Conv<24, 24, 3> lag1;
    Conv<24, 6> lag2;
    Conv<12, 32> mix;
    Block<18> lag{kind >= 3 ? M : 0};
    Block<24> l1{kind >= 3 ? M : 0}, l2{kind >= 3 ? M : 0};
    Block<6> del{kind >= 3 ? M : 0};
    Block<12> back{kind >= 3 ? B : 0};
    V tmp = V(B);
    Floats wave = Floats(M);
    std::unique_ptr<Quiet> quiet;
    Worker(int path, const float *weights, int count, int future) : kind(path), preview(future)
    {
        const float *p = weights;
        in.load(p);
        mid.load(p);
        end.load(p);
        out.load(p);
        if (kind >= 2)
        {
            wide0.load(p);
            wide1.load(p);
            wide2.load(p);
            wide3.load(p);
        }
        if (kind >= 3)
        {
            lag0.load(p);
            lag1.load(p);
            lag2.load(p);
            mix.load(p);
            for (int i = 0; i < M; i++)
            {
                auto *f = lag.at(i);
                float t = (i < M / 2 ? i : i - M) / 48000.f;
                f[14] = float((t > 0) - (t < 0));
                f[15] = std::log1p(std::abs(t) * 1000.f) / 3.f - 1.f;
                f[16] = std::tanh(t * 70.f);
                f[17] = std::exp(-std::abs(t) * 200.f);
            }
        }
        if (kind >= 4)
            quiet = std::make_unique<Quiet>(p);
        if (p - weights != count)
            throw std::runtime_error("Estimator shape");
    }
    void capture(int frame, const C *wet, const C *neural) noexcept override
    {
        auto &f = spectra[12 + frame];
        std::copy_n(wet, B, f.x.data());
        std::copy_n(neural, B, f.y.data());
    }
    void stats(const C *response, const double *total, int old)
    {
        const int offset = 12 - 3 * old, midpoint = offset + (20 - offset) / 2;
        std::fill_n(x0.data(), B, 0.f);
        std::fill_n(x1.data(), B, 0.f);
        std::fill_n(c0.data(), B, C{});
        std::fill_n(c1.data(), B, C{});
        std::fill_n(peakY.data(), B, 0.f);
        std::fill_n(yy.data(), B, 0.f);
        std::fill_n(curX.data(), B, 0.f);
        for (int i = offset; i < 20; i++)
        {
            const auto &f = spectra[i];
            auto &powX = (i < midpoint ? x0 : x1);
            auto &xy = (i < midpoint ? c0 : c1);
            for (int j = 0; j < B; j++)
            {
                float a = energy(f.x[j]), b = energy(f.y[j]);
                C c = cross(f.y[j], f.x[j]);
                powX[j] += a;
                xy[j].r += c.r;
                xy[j].i += c.i;
                yy[j] += b;
                peakY[j] = std::max(peakY[j], b);
                if (i >= 12 && kind >= 4)
                    curX[j] += a;
            }
        }
        float top = 0.f;
        for (int j = 0; j < B; j++)
        {
            xx[j] = float(total[j]);
            top = std::max(top, xx[j]);
            kx[j] = energy(response[j]);
        }
        const float floor = std::max(1.e-16f, 1.e-7f * top);
        for (int j = 0; j < B; j++)
        {
            float sk = 0.f, sr = 0.f, si = 0.f, sx = 0.f, sy = 0.f;
            for (int t = std::max(0, j - 16); t <= std::min(B - 1, j + 16); t++)
            {
                sk += kx[t];
                sr += response[t].r;
                si += response[t].i;
                sx += xx[t];
                sy += yy[t];
            }
            const float div = 1.f / (std::min(B - 1, j + 16) - std::max(0, j - 16) + 1);
            const float rms = std::clamp(std::sqrt(sk * div), 1.e-5f, 3.f);
            const float den = xx[j] + floor;
            const float local = 1.f / rms;
            limit[j] = .55f * (.65f * rms + .35f * std::min(3.f, std::sqrt(kx[j]))) * std::sqrt(xx[j] / den);
            auto *u = full.at(j);
            u[0] = response[j].r * local;
            u[1] = response[j].i * local;
            u[2] = std::log(rms) * .4f;
            u[3] = sr * local * div;
            u[4] = si * local * div;
            u[5] = float(j) / (B - 1);
            const float coh = std::sqrt(den / (yy[j] + floor));
            u[6] = response[j].r * coh;
            u[7] = response[j].i * coh;
            u[8] = .5f * std::log(den / (sx * div + floor));
            u[9] = .5f * std::log((yy[j] + floor) / (sy * div + floor));
            u[10] = (c0[j].r / (x0[j] + floor) - c1[j].r / (x1[j] + floor)) * local;
            u[11] = (c0[j].i / (x0[j] + floor) - c1[j].i / (x1[j] + floor)) * local;
            u[12] = std::log(den / floor) * .15f - 1.f;
            u[13] = 2.f * peakY[j] / (yy[j] + floor) - 1.f;
            for (int a = 0; a < 6; a++)
                u[a] = clamp(u[a], 4.f);
            for (int a = 6; a < 14; a++)
                u[a] = clamp(u[a], 4.f);
        }
    }
    void wide()
    {
        for (int j = 0; j < Coarse; j++)
        {
            auto *y = coarse.at(j);
            std::fill_n(y, 14, 0.f);
            for (int k = 32 * j - 16; k <= 32 * j + 16; k++)
            {
                const auto *x = full.at(k < 0 ? -k : (k < B ? k : 2 * (B - 1) - k));
                for (int c = 0; c < 14; c++)
                    y[c] += x[c] * (1.f / 33);
            }
        }
        wide0.run(coarse, q1, Coarse, true);
        wide1.run(q1, q2, Coarse, true);
        wide2.run(q2, q1, Coarse, true);
        wide3.run(q1, q2, Coarse);
        for (int j = 0; j < B; j++)
        {
            auto *y = m1.at(j);
            const auto *a = q2.at(j / 32);
            const auto *b = q2.at(std::min(j / 32 + 1, Coarse - 1));
            const float f = (j % 32) / 32.f;
            for (int c = 0; c < 32; c++)
                y[c] += a[c] + (b[c] - a[c]) * f;
        }
    }
    void delays(FFT &fft)
    {
        // Reversing time evaluates the conjugate branch without a second FFT.
        for (int c : {0, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13})
        {
            for (int j = 0; j < B; j++)
            {
                const auto *f = full.at(j);
                C k = {f[0], f[1]}, h = {f[6], f[7]};
                switch (c)
                {
                case 0:
                    tmp[j] = k;
                    break;
                case 2:
                    tmp[j] = {std::sqrt(energy(k)), 0};
                    break;
                case 3:
                    tmp[j] = {f[2], 0};
                    break;
                case 4:
                    tmp[j] = scale(k, 1.f / std::max(1.e-10f, std::sqrt(energy(k))));
                    break;
                case 6:
                    tmp[j] = h;
                    break;
                case 8:
                    tmp[j] = {std::sqrt(energy(h)), 0};
                    break;
                case 13:
                    tmp[j] = {std::sqrt(f[10] * f[10] + f[11] * f[11]), 0};
                    break;
                default:
                    tmp[j] = {f[c == 9 ? 8 : c == 10 ? 9 : c == 11 ? 12 : 13], 0};
                    break;
                }
            }
            fft.inverse(tmp.data(), wave.data());
            for (int j = 0; j < M; j++)
                wave[j] = std::asinh(wave[j] * (1.7f / 256));
            for (int j = 0; j < M; j++)
                lag.at(j)[c] = wave[j];
            if (c == 0 || c == 4 || c == 6)
                for (int j = 0; j < M; j++)
                    lag.at(j)[c + 1] = wave[(M - j) & (M - 1)];
        }
        lag0.run(lag, l1, M, true, true);
        lag1.run(l1, l2, M, true, true);
        lag2.run(l2, del, M);
        for (int c = 0; c < 6; c++)
        {
            for (int j = 0; j < M; j++)
                wave[j] = del.at(j)[c];
            fft.forward(wave.data(), tmp.data());
            for (int j = 0; j < B; j++)
            {
                back.at(j)[c] = 3.f * clamp(tmp[j].r / 256.f, 3.f);
                back.at(j)[c + 6] = 3.f * clamp(tmp[j].i / 256.f, 3.f);
            }
        }
        mix.run(back, m2, B);
        for (int j = 0; j < B * 32; j++)
            m1.at()[j] += m2.at()[j];
    }
    void evaluate(const C *response, const double *total, int old, const float *wet, const float *neural,
                  float *ir, FFT &fft, const float *window, const float *taper) noexcept override
    {
        stats(response, total, old);
        in.run(full, m1, B);
        if (kind >= 2)
            wide();
        if (kind >= 3)
            delays(fft);
        if (quiet)
            quiet->calculate(wet, neural, ir, fft, spectra, curX, limit, window, m1, m2);
        activate(m1.at(), B * 32);
        mid.run(m1, m2, B, true);
        end.run(m2, m1, B, true);
        out.run(m1, output, B);
        for (int j = 0; j < B; j++)
        {
            const float *extra = quiet ? quiet->addition.at(j) : nullptr;
            const auto *u = output.at(j);
            tmp[j] = {limit[j] * std::tanh(u[0] + (extra ? extra[0] : 0.f)),
                      limit[j] * std::tanh(u[1] + (extra ? extra[1] : 0.f))};
        }
        fft.inverse(tmp.data(), wave.data());
        const int future = preview;
        for (int j = 0; j < future + 1 + Past; j++)
            ir[j] += wave[(j + M - future) & (M - 1)] * taper[j];
    }
    void commit() noexcept override
    {
        // Drop frames 0..2 and retain the three oldest frames of this fit.
        std::rotate(spectra.begin(), spectra.begin() + 3, spectra.begin() + 15);
    }
    void copyHistory(const RoomEstimator &source, bool pending) noexcept override
    {
        const auto &from = static_cast<const Worker &>(source);
        for (int i = 0; i < (pending ? 15 : 12); ++i)
        {
            std::copy_n(from.spectra[i].x.data(), B, spectra[i].x.data());
            std::copy_n(from.spectra[i].y.data(), B, spectra[i].y.data());
        }
    }
};

} // namespace
} // namespace dereverb
