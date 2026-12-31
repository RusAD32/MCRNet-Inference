#include "RoomLearning.h"
#include "MCRNetHistory.h"
#include "RoomEstimator.h"
#include "RoomGuard.h"
#include <bitset>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <thread>

namespace dereverb
{
namespace
{
using Complex = RealFFT::Complex;
constexpr int hop = 512, windowSize = 3072, bins = windowSize / 2 + 1, maxPreview = LargeHistory::preview;
constexpr int overlap = windowSize / hop - 1;
constexpr int historyHops = 375, refresh = 96, check = 24, margin = 20, fade = 19;
constexpr int historySamples = historyHops * hop, checkSamples = 72000;
constexpr double minimumInputPower = 1.e-9; // -90 dBFS RMS
constexpr int fftSize = 65536, fitBins = fftSize / 2 + 1;
constexpr int past = 16384, maxTaps = 48 * hop + past + 1;
constexpr int maxParts = (maxTaps + hop - 1) / hop;
constexpr int maxBand = 96 * 448;
struct Geometry
{
    explicit Geometry (int key) : tag (key) {}
    const int tag;
    const RoomModel model = RoomModel (tag % 4);
    const RoomQuality quality = RoomQuality (tag / 4);
    const bool compact = model == RoomModel::fast;
    const bool large = model == RoomModel::large;
    const bool learned = quality != RoomQuality::standard;
    const int band = 96 * (compact ? 48 : large ? 448 : model == RoomModel::alternate ? 144 : 128);
    const int lookahead = compact ? 2 : large ? maxPreview : 8;
    const int support = large ? 48 : lookahead;
    const int future = support * hop;
    const int taps = future + past + 1;
    const int parts = (taps + hop - 1) / hop;
    const int extra = (large || compact) ? 0 : 2; // backend padding after a complete synthesis hop
    // Use the short-preview calibration only on the tested combinations.
    const bool wideFull = (model == RoomModel::wide || model == RoomModel::alternate)
                       && quality == RoomQuality::full;
    const bool fastLight = compact && quality == RoomQuality::light;
    const bool calibrated = wideFull || fastLight;
    const float phase = wideFull ? .90f : fastLight ? .84f : learned ? .78f : .67f;
    const float magnitude = learned ? (large ? .22f : .11f) : 0.f;
    RoomEstimator::Kind kind() const noexcept
    {
        if (quality == RoomQuality::light) return RoomEstimator::Kind::broad;
        return large ? RoomEstimator::Kind::adaptive : RoomEstimator::Kind::delay;
    }
};
constexpr int firstFit = historyHops + margin;
constexpr int lead = margin + 1 - overlap; // 16 hops from finalised audio to application
static_assert (lead > overlap && check > lead && refresh % check == 0 && check > fade);
constexpr int signatureSize = 8192, signatureBins = signatureSize / 2 + 1;
constexpr int low = 18, high = 512; // 100 Hz .. 3 kHz
using Signature = std::array<Complex, high - low>;
using Audio = std::array<float, historySamples>;
using Partition = std::array<Complex, hop + 1>;
using Kernel = std::array<Partition, maxParts>;
using Spectrum = std::array<Complex, bins>;
using Impulse = std::array<float, maxTaps>;
using Bands = std::array<std::array<float, maxBand>, 2>;

size_t profileFloats (const Geometry& g) noexcept
{
    return static_cast<size_t> (2 * g.band + g.taps + 2 * (high - low));
}
void partition (const Impulse& ir, Kernel& kernel, RealFFT& fft, float* buffer, int taps) noexcept
{
    const auto parts = (taps + hop - 1) / hop;
    for (int p = 0; p < parts; ++p)
    {
        std::fill_n (buffer, 2 * hop, 0.f);
        std::copy_n (ir.data() + p * hop, std::min (hop, taps - p * hop), buffer);
        fft.forward (buffer, kernel[p].data());
        for (auto& v : kernel[p]) { v.r /= 2 * hop; v.i /= 2 * hop; }
    }
}

float unit (double x) noexcept { return static_cast<float> (std::clamp (x, 0.0, 1.0)); }
double power (Complex x) noexcept { return double (x.r) * x.r + double (x.i) * x.i; }
double dot (Complex x, Complex y) noexcept { return double (x.r) * y.r + double (x.i) * y.i; }

struct History
{
    Audio wet {}, neural {};
    int next = 0;
    void copyTo (History& dest, int length) const noexcept
    {
        const int offset = (next + historySamples - length) % historySamples;
        const int count = std::min (length, historySamples - offset);
        auto copy = [=] (const Audio& src, Audio& dst)
        {
            std::copy_n (src.data() + offset, count, dst.data());
            std::copy_n (src.data(), length - count, dst.data() + count);
        };
        copy (wet, dest.wet);
        copy (neural, dest.neural);
    }
};

struct FitResult
{
    Kernel kernel {};
    Impulse impulse {};
    Signature reference {}, recent {};
    bool valid = false;
    int retained = 0;
};

// All long transforms, activity checks and partition preparation are done on
// the fit thread. It reads a private, immutable snapshot of the aligned waveforms.
struct Fitter : Geometry
{
    struct Earlier
    {
        std::array<float, fitBins> pow {}, x {}, y {};
    };
    // Only the first three frames fall out of the sliding four-second
    // analysis window at a refresh. Retain up to four of those groups.
    struct Extension
    {
        explicit Extension (const Geometry& g, const RoomWeights& weights) : estimator (makeRoomEstimator (g.kind(), g.future, weights))
        {
            for (auto& frame : saved) frame = std::make_unique<Earlier>();
        }
        std::unique_ptr<RoomEstimator> estimator;
        std::unique_ptr<Earlier> first = std::make_unique<Earlier>();
        std::array<std::unique_ptr<Earlier>, 4> saved;
        int pos = 0, used = 0;
        Signature prior {};
    };
    static_assert (refresh * hop == 3 * fftSize / 4);
    static_assert ((historySamples - fftSize) / (fftSize / 4) + 1 == 8);
    std::unique_ptr<Extension> ext;
    RealFFT fitFft { fftSize }, smallFft { signatureSize }, partitionFft { hop * 2 };
    std::array<float, fftSize> window {}, scratch {};
    std::array<float, signatureSize> smallWindow {};
    Impulse taper {};
    std::array<double, fitBins> xx {}, re {}, im {};
    std::array<double, signatureBins> yy {};
    std::array<Complex, fitBins> a {}, b {};
    static constexpr int radius = 75;
    std::array<double, 2 * radius + 1> smooth {};

    explicit Fitter (const Geometry& g, const RoomWeights& weights) : Geometry (g), ext (learned ? std::make_unique<Extension> (g, weights) : nullptr)
    {
        constexpr double pi = std::numbers::pi;
        auto hann = [] (auto& w)
        {
            for (int i = 0; i < static_cast<int> (w.size()); ++i)
                w[i] = static_cast<float> (0.5 - 0.5 * std::cos (2 * std::numbers::pi * i / (w.size() - 1)));
        };
        hann (window);
        hann (smallWindow);
        for (int i = 0; i < taps; ++i)
        {
            const auto t = std::min ({ 1., double (i) / (future / 4 - 1), double (taps - 1 - i) / (past / 4 - 1) });
            taper[i] = static_cast<float> ((0.5 - 0.5 * std::cos (pi * t)) / fftSize);
        }
        constexpr double sigma = 110.0 * signatureSize / 48000;
        double total = 0;
        for (int k = -radius; k <= radius; ++k)
            total += smooth[k + radius] = std::exp (-0.5 * k * k / (sigma * sigma));
        for (auto& s : smooth) s /= total;
    }

    bool active (const History& data) const noexcept
    {
        std::array<double, historySamples / 960> levels {};
        double input = 0;
        for (int i = 0; i < historySamples; ++i)
        {
            input += double (data.wet[i]) * data.wet[i];
            levels[i / 960] += double (data.neural[i]) * data.neural[i];
        }
        const auto threshold = std::max (960.e-9, *std::max_element (levels.begin(), levels.end()) * .01);
        return input >= historySamples * minimumInputPower
            && std::count_if (levels.begin(), levels.end(), [threshold] (double v) { return v > threshold; }) >= 20;
    }

    // Long-window least squares uses Y * conj(X). The signature uses the
    // opposite sign for both observations, so their real dot product is unchanged.
    template <int size>
    int accumulate (const History& data, int start, int end, RealFFT& fft, const float* w) noexcept
    {
        constexpr int count = size / 2 + 1;
        std::fill_n (xx.data(), count, 0.);
        std::fill_n (re.data(), count, 0.);
        std::fill_n (im.data(), count, 0.);
        if constexpr (size == signatureSize) yy.fill (0.);
        int frames = 0;
        for (int p = start; p + size <= end; p += size / 4)
        {
            ++frames;
            for (int i = 0; i < size; ++i) scratch[i] = data.wet[p + i] * w[i];
            fft.forward (scratch.data(), a.data());
            for (int i = 0; i < size; ++i) scratch[i] = data.neural[p + i] * w[i];
            fft.forward (scratch.data(), b.data());
            if constexpr (size == fftSize)
            {
                if (ext)
                {
                    ext->estimator->capture (frames - 1, a.data(), b.data());
                    if (p < refresh * hop)
                        for (int k = 0; k < count; ++k)
                        {
                            ext->first->pow[k] += float (power (a[k]));
                            ext->first->x[k] += float (dot (a[k], b[k]));
                            ext->first->y[k] += a[k].r * b[k].i - a[k].i * b[k].r;
                        }
                }
            }
            for (int k = 0; k < count; ++k)
            {
                xx[k] += power (a[k]);
                if constexpr (size == signatureSize) yy[k] += power (b[k]);
                re[k] += dot (a[k], b[k]);
                im[k] += double (a[k].r) * b[k].i - double (a[k].i) * b[k].r;
            }
        }
        return frames;
    }

    bool fit (const History& data, Impulse& ir, Kernel& kernel, int earlier) noexcept
    {
        if (! active (data)) return false;
        if (ext)
        {
            ext->first->pow.fill (0);
            ext->first->x.fill (0);
            ext->first->y.fill (0);
        }
        accumulate<fftSize> (data, 0, historySamples, fitFft, window.data());
        for (int i = 0; i < earlier; ++i)
            for (int k = 0; k < fitBins; ++k)
            {
                xx[k] += ext->saved[i]->pow[k];
                re[k] += ext->saved[i]->x[k];
                im[k] += ext->saved[i]->y[k];
            }
        const auto peak = *std::max_element (xx.begin(), xx.end());
        if (! (peak > 1.e-10) || ! std::isfinite (peak)) return false;
        for (int k = 0; k < fitBins; ++k)
        {
            const auto inv = 1. / (xx[k] + 1.e-7 * peak);
            a[k] = { float (re[k] * inv), float (im[k] * inv) };
        }
        fitFft.inverse (a.data(), scratch.data());
        for (int k = 0; k < taps; ++k)
        {
            ir[k] = scratch[(k + fftSize - future) % fftSize] * taper[k];
            if (! std::isfinite (ir[k])) return false;
        }
        if (ext)
        {
            ext->estimator->evaluate (a.data(), xx.data(), earlier, data.wet.data(), data.neural.data(),
                                      ir.data(), fitFft, window.data(), taper.data());
            for (int k = 0; k < taps; ++k)
                if (! std::isfinite (ir[k]) || std::abs (ir[k]) > 32.f) return false;
        }
        partition (ir, kernel, partitionFft, scratch.data(), taps);
        return true;
    }

    void signature (const History& data, int start, int end, Signature& result) noexcept
    {
        const auto frames = accumulate<signatureSize> (data, start, end - 7168, smallFft, smallWindow.data());
        const auto peak = std::max (*std::max_element (xx.begin(), xx.begin() + signatureBins),
                                    *std::max_element (yy.begin(), yy.end()));
        const auto floor = std::max (1.e-12 * frames, peak * 1.e-7);
        for (int k = 0; k < high + radius; ++k)
        {
            const auto inv = 1. / std::sqrt ((xx[k] + floor) * (yy[k] + floor));
            a[k] = { float (re[k] * inv), float (im[k] * inv) };
        }
        for (int k = low; k < high; ++k)
        {
            double r = 0, i = 0;
            for (int j = -radius; j <= radius; ++j)
            {
                const auto v = a[k + j < 0 ? -1 - k - j : k + j];
                r += smooth[j + radius] * v.r;
                i += smooth[j + radius] * v.i;
            }
            result[k - low] = { float (a[k].r - r), float (a[k].i - i) };
        }
    }

    void run (const History& data, bool full, FitResult& result) noexcept
    {
        const auto length = full ? historySamples : checkSamples;
        signature (data, length - checkSamples, length, result.recent);
        result.retained = ext ? ext->used : 0;
        if (result.retained)
        {
            double aa = 0, bb = 0, ab = 0;
            for (size_t i = 0; i < ext->prior.size(); ++i)
            {
                aa += power (ext->prior[i]);
                bb += power (result.recent[i]);
                ab += dot (ext->prior[i], result.recent[i]);
            }
            if (ab < .35 * std::sqrt (aa * bb) + 1.e-14) result.retained = 0;
        }
        result.valid = full && fit (data, result.impulse, result.kernel, result.retained);
        if (result.valid) signature (data, 0, length, result.reference);
        else if (full) result.retained = 0;
    }

    // Only accepted jobs may advance history. No stale fit can re-enter after
    // a seek, room change or missed deadline. This exchanges preallocated rows.
    void commit (const FitResult& fit) noexcept
    {
        if (! ext) return;
        if (! fit.retained) clear();
        if (! fit.valid) return;
        ext->estimator->commit();
        ext->first.swap (ext->saved[ext->pos]);
        ext->pos = (ext->pos + 1) % 4;
        ext->used = std::min (4, fit.retained + 1);
        ext->prior = fit.reference;
    }
    void clear() noexcept { if (ext) ext->used = ext->pos = 0; }

    void copyFrom (const Fitter& other, bool pending) noexcept
    {
        if (! ext) return;
        const auto& from = *other.ext;
        ext->pos = from.pos;
        ext->used = from.used;
        ext->prior = from.prior;
        for (int i = 0; i < from.used; ++i) *ext->saved[i] = *from.saved[i];
        if (pending) *ext->first = *from.first;
        if (pending || from.used) ext->estimator->copyHistory (*from.estimator, pending);
    }
};

float confidence (const Signature& a, const Signature& b) noexcept
{
    double aa = 0, bb = 0, ab = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        aa += power (a[i]); bb += power (b[i]); ab += dot (a[i], b[i]);
    }
    const auto corr = ab / std::max (1.e-15, std::sqrt (aa * bb));
    return unit ((corr - .25) / .30);
}

// A single bounded job per channel. The audio side owns due, the immutable
// input stays valid until the scheduled hand-off. A reset invalidates that
// hand-off even if a calculation is still in flight. Only an offline render
// or teardown may wait for a job.
struct FitWorker
{
    explicit FitWorker (const Geometry& g, const RoomWeights& weights) : fitter (g, weights) {}
    enum Phase { idle, running, ready, quit };
    std::atomic<Phase> phase { idle };
    History input;
    FitResult result;
    Fitter fitter;
    bool full = false, clearNeeded = false;
    int64_t due = -1;
    std::thread thread { [this]
    {
        for (;;)
        {
            auto state = phase.load (std::memory_order_acquire);
            if (state == quit) return;
            if (state != running)
            {
                phase.wait (state, std::memory_order_acquire);
                continue;
            }
            fitter.run (input, full, result);
            phase.store (ready, std::memory_order_release);
            phase.notify_one();
        }
    } };

    ~FitWorker()
    {
        phase.wait (running, std::memory_order_acquire);
        phase.store (quit, std::memory_order_release);
        phase.notify_one();
        thread.join();
    }
    void invalidate() noexcept
    {
        due = -1;
        clearNeeded = true;
    }
    void submit (int64_t target, bool update) noexcept
    {
        due = target;
        full = update;
        phase.store (running, std::memory_order_release);
        phase.notify_one();
    }
    bool schedule (const History& history, int64_t target, bool update) noexcept
    {
        if (phase.load (std::memory_order_acquire) == running) return false;
        if (clearNeeded) { fitter.clear(); clearNeeded = false; }
        history.copyTo (input, update ? historySamples : checkSamples);
        submit (target, update);
        return true;
    }
    void fork (const FitWorker& other) noexcept
    {
        invalidate();
        if (phase.load (std::memory_order_acquire) == running || other.clearNeeded) return;
        // The fit thread only writes pending rows. Committed frames are
        // immutable until collect(), even on a split during a refresh.
        const bool finished = other.phase.load (std::memory_order_acquire) == ready;
        const bool pending = other.due >= 0 && finished && other.result.valid;
        fitter.copyFrom (other.fitter, pending);
        clearNeeded = false;
        if (other.due < 0) return;
        input = other.input;
        if (finished)
        {
            full = other.full;
            result = other.result;
            due = other.due;
            phase.store (ready, std::memory_order_release);
        }
        else submit (other.due, other.full);
    }
    bool collect (bool offline) noexcept
    {
        due = -1;
        if (offline) phase.wait (running, std::memory_order_acquire);
        if (phase.load (std::memory_order_acquire) != ready) { invalidate(); return false; }
        fitter.commit (result);
        return true;
    }
};

struct Correction
{
    Kernel kernel {};
    Signature reference {};
    std::array<float, windowSize> filtered {};
    float trust = 1.f;
    bool active = false;
};

struct Stream
{
    History history;
    std::array<std::array<float, hop>, maxPreview + overlap + 1> wetDelay {};
    std::array<std::array<Complex, 193>, maxPreview + 1> wetSpectra {};
    std::array<float, windowSize> overlapAdd {};
    Kernel delays {};
    Correction profiles[2];
    int current = 0, pos = 0, raw = 0, wet = 0, quiet = 0;
    int64_t inputFrame = 0, start = 0, transition = -1;
    std::bitset<maxPreview + overlap + 1> changes {};
    int64_t correctedThrough = -1;
    float peak = 1.e-10f, nextTrust = 1.f;
    uint32_t epoch = 0;
    bool enabled = false, frozen = false, pendingFreeze = false;
    bool hasBands = false;
    Bands bands {};

    Correction& oldProfile() noexcept { return profiles[current]; }
    Correction& incoming() noexcept { return profiles[1-current]; }
};
}

// All model/filter combinations share one reset generation and one lock.
// Each selection owns compact coefficient arrays, never another learner.
// Only the host allocates them, during preparation or project restore.
struct RoomMonitor::Store
{
    static constexpr int configs = 12;
    static constexpr uint32_t linked = 1, left = 2, right = 4, stereo = left | right;
    static constexpr uint64_t lockBit = uint64_t { 1 } << (configs * 3);
    static bool valid (int tag) noexcept { return tag >= 0 && tag < configs; }
    struct Profile
    {
        // A single lock-free snapshot for all twelve three-bit channel
        // masks, the shared freeze flag and the generation of the active fit.
        uint64_t epoch : 27 = 0;
        uint64_t flags : 37 = 0;
        static int shift (int tag) noexcept { return 3 * tag; }
        uint32_t mask (int tag) const noexcept
        {
            return valid (tag) ? uint32_t ((flags >> shift (tag)) & 7u) : 0;
        }
        void set (int tag, uint32_t m) noexcept
        {
            flags = (flags & ~(uint64_t { 7 } << shift (tag))) | (uint64_t { m } << shift (tag));
        }
        bool has (int tag, int ch) const noexcept { return (mask (tag) & (linked | (left << ch))) != 0; }
        bool frozen() const noexcept { return (flags & lockBit) != 0; }
    };
    static_assert (std::atomic<Profile>::is_always_lock_free);
    // Clang with libstdc++ 16 can reject atomic's constrained default
    // constructor while the enclosing Store is still incomplete.
    std::atomic<Profile> current { Profile { 0, 0 } };
    std::atomic<int> selected { 0 };
    std::atomic<bool> newProfile { false };
    using Bank = std::array<std::array<std::vector<float>, 2>, configs>;
    Bank slots;

    // Project saves and playback starts can read the same snapshot at once.
    // Writers claim exclusive access only when no reader is using the buffers.
    static constexpr unsigned writing = 1u << 31;
    std::atomic<unsigned> users { 0 };
    bool tryRead() noexcept
    {
        if (users.fetch_add (1) < writing) return true;
        endRead();
        return false;
    }
    void endRead() noexcept { users.fetch_sub (1); }
    bool tryWrite() noexcept
    {
        unsigned empty = 0;
        return users.compare_exchange_strong (empty, writing);
    }
    void endWrite() noexcept { users.fetch_sub (writing); }

    // Host-only. Fit publication and audio recall use the nonblocking try methods.
    struct Writer
    {
        Store& store;
        explicit Writer (Store& owner) : store (owner)
        {
            while (! store.tryWrite()) std::this_thread::yield();
        }
        ~Writer() { store.endWrite(); }
    };
    void prepare (const Geometry& g, int channel)
    {
        Writer guard (*this);
        slots[g.tag][channel].resize (profileFloats (g));
    }

    void offer (const Geometry& g, uint32_t epoch, int channel, bool mono,
                const Bands& bands, const FitResult& fit) noexcept
    {
        if (! tryWrite()) return;
        auto before = current.load();
        if (before.epoch == epoch && (! before.frozen() || ! before.has (g.tag, channel)))
        {
            const auto prior = before.mask (g.tag);
            const auto updated = mono ? linked : (prior & stereo) | (left << channel);
            auto next = before;
            next.set (g.tag, updated);
            // Readers cannot see the data until endWrite. A reset invalidates
            // every channel at once, even if it races this publication.
            if (current.compare_exchange_strong (before, next))
            {
                auto* dst = slots[g.tag][channel].data();
                for (const auto& layer : bands) dst = std::copy_n (layer.data(), g.band, dst);
                dst = std::copy_n (fit.impulse.data(), g.taps, dst);
                std::memcpy (dst, fit.reference.data(), sizeof (Signature));
                if (prior != updated) newProfile.store (true);
            }
        }
        endWrite();
    }
};

RoomMonitor::RoomMonitor (RoomWeights w) : weights (w), store (std::make_unique<Store>()) {}
RoomMonitor::~RoomMonitor() = default;
void RoomMonitor::configure (RoomModel model, RoomQuality quality) noexcept
{
    store->selected.store (int (model) + 4 * int (quality));
    resetCapture();
}
bool RoomMonitor::hasStoredProfile() const noexcept { return (store->current.load().flags & ~Store::lockBit) != 0; }
bool RoomMonitor::hasProfile() const noexcept { return store->current.load().mask (store->selected.load()) != 0; }
bool RoomMonitor::frozen() const noexcept { return store->current.load().frozen(); }
bool RoomMonitor::takeNewProfile() noexcept { return store->newProfile.exchange (false); }
bool RoomMonitor::separateChannels() const noexcept
{
    return (store->current.load().mask (store->selected.load()) & Store::stereo) != 0;
}
void RoomMonitor::resetCapture() noexcept { progress.store (0); }
void RoomMonitor::forgetModel (RoomModel model) noexcept
{
    if (int (model) < 0 || int (model) >= 4) return;
    auto before = store->current.load();
    for (;;)
    {
        auto next = before;
        // Only the active learner can have a fit in flight. Invalidate it
        // even if the current filter has not yet published an estimate.
        ++next.epoch;
        for (int tag = int (model); tag < Store::configs; tag += 4)
            next.set (tag, 0);
        // Keep the shared lock while another model still has a saved room.
        if (next.flags == Store::lockBit) next.flags = 0;
        if (store->current.compare_exchange_weak (before, next)) break;
    }
    resetCapture();
}

void RoomMonitor::forgetAll() noexcept
{
    auto p = store->current.load();
    while (! store->current.compare_exchange_weak (p, Store::Profile { p.epoch + 1u })) {}
    store->newProfile.store (false);
    progress.store (0);
}
bool RoomMonitor::freeze (bool enable) noexcept
{
    auto p = store->current.load();
    while (p.frozen() != enable && (! enable || p.mask (store->selected.load()) != 0))
    {
        auto next = p;
        next.flags ^= Store::lockBit;
        if (store->current.compare_exchange_weak (p, next)) return true;
    }
    return false;
}

std::vector<float> RoomMonitor::save (bool* wasFrozen) const
{
    if (wasFrozen) *wasFrozen = false;
    if (! hasStoredProfile()) return {};
    while (! store->tryRead()) std::this_thread::yield();
    struct Reader { Store& s; ~Reader() { s.endRead(); } } guard { *store };
    const auto p = store->current.load();
    int count = 0;
    size_t floats = 0;
    bool partial = false;
    for (int tag = 0; tag < Store::configs; ++tag)
        if (const auto mask = p.mask (tag))
        {
            ++count;
            partial |= mask == Store::left || mask == Store::right;
            floats += 2 + profileFloats (Geometry (tag)) * (mask == Store::stereo ? 2 : 1);
        }
    if (count == 0) return {};
    if (wasFrozen) *wasFrozen = p.frozen();
    // Keep a single complete profile byte-compatible with version 2.
    const bool bank = count > 1 || partial;
    std::vector<float> result;
    result.reserve (floats + (bank ? 2 : 1));
    result.push_back (bank ? 3.f : 2.f);
    if (bank) result.push_back (float (count));
    for (int tag = 0; tag < Store::configs; ++tag)
    {
        const auto mask = p.mask (tag);
        if (! mask) continue;
        result.push_back (float (tag));
        result.push_back (bank ? float (mask) : (mask == Store::stereo ? 2.f : 1.f));
        for (int c = 0; c < 2; ++c)
            if (mask & ((c == 0 ? Store::linked : 0u) | (Store::left << c)))
            {
                const auto& src = store->slots[tag][c];
                result.insert (result.end(), src.begin(), src.end());
            }
    }
    return result;
}

bool RoomMonitor::restore (const void* data, size_t bytes, bool freezeOnLoad)
{
    forgetAll();
    if (! data || bytes % sizeof (float) || bytes < 3 * sizeof (float)
        || bytes > 6 * 1024 * 1024) return false;
    const auto* src = static_cast<const unsigned char*> (data);
    for (size_t i = 0; i < bytes; i += sizeof (float))
    {
        float sample;
        std::memcpy (&sample, src + i, sizeof (sample));
        if (! std::isfinite (sample) || std::abs (sample) > 32.f) return false;
    }
    const auto read = [&] () -> int
    {
        if (bytes < sizeof (float)) return -1;
        float value;
        std::memcpy (&value, src, sizeof (value));
        src += sizeof (value);
        bytes -= sizeof (value);
        return value == float (int (value)) ? int (value) : -1;
    };
    const auto legacySize = profileFloats (Geometry (0)) * sizeof (float);
    const bool legacy = bytes == legacySize || bytes == 2 * legacySize;
    const int version = legacy ? 1 : read();
    if (! legacy && version != 2 && version != 3) return false;
    const int count = version == 3 ? read() : 1;
    if (count < 1 || count > Store::configs) return false;
    Store::Profile next;
    Store::Bank incoming;
    for (int i = 0; i < count; ++i)
    {
        const int tag = legacy ? 0 : read();
        if (! Store::valid (tag) || next.mask (tag)) return false;
        int mask = legacy ? (bytes == legacySize ? 1 : 2) : read();
        if (version < 3 && mask != 1 && mask != 2) return false;
        if (version < 3 && mask == 2) mask = Store::stereo;
        if (mask != Store::linked && mask != Store::left && mask != Store::right && mask != Store::stereo) return false;
        next.set (tag, uint32_t (mask));
        const auto n = profileFloats (Geometry (tag));
        for (int c = 0; c < 2; ++c)
        {
            if (! (mask & ((c == 0 ? Store::linked : 0u) | (Store::left << c)))) continue;
            if (n * sizeof (float) > bytes) return false;
            incoming[tag][c].resize (n);
            std::memcpy (incoming[tag][c].data(), src, n * sizeof (float));
            src += n * sizeof (float);
            bytes -= n * sizeof (float);
        }
    }
    if (bytes) return false;
    Store::Writer guard (*store);
    next.epoch = store->current.load().epoch + 1;
    if (freezeOnLoad) next.flags |= Store::lockBit;
    for (int tag = 0; tag < Store::configs; ++tag)
        for (int c = 0; c < 2; ++c)
            if (! incoming[tag][c].empty()) store->slots[tag][c].swap (incoming[tag][c]);
    store->current.store (next);
    return true;
}

struct RoomLearning::Impl : Geometry
{
    Impl (RoomMonitor* view, int index)
        : Geometry (view->store->selected.load()), monitor (index == 0 ? view : nullptr),
          shared (*view), channel (index), worker (*this, view->weights.forModel (model)), guard (learned && large) {}
    RoomMonitor* monitor;
    RoomMonitor& shared;
    const int channel;
    bool linked = false, seed = false, captured = false;
    Impulse recallImpulse {};
    RealFFT partFft { hop * 2 };
    FitWorker worker;
    RoomGuard guard;
    Stream s;
    std::array<float, windowSize> time {};
    Partition sum {};
    Spectrum estimate {}, corrected {};
    bool offline = false, processed = false, changed = false;
    int activeHops = 0, idleHops = 0;

    void clearProfile (int64_t start, bool roomChange = false) noexcept
    {
        worker.invalidate();
        s.epoch = shared.store->current.load().epoch;
        s.frozen = s.pendingFreeze = false;
        guard.reset();
        s.correctedThrough = -1;
        s.start = start;
        s.transition = -1;
        s.current = 0;
        s.oldProfile().active = s.incoming().active = false;
        s.history.next = 0;
        // On a room edit the next complete raw hop starts at the cut. The
        // uncorrected overlap contains the first samples needed for that hop.
        if (! roomChange) s.overlapAdd.fill (0);
        s.peak = 1.e-10f;
        s.hasBands = false;
        s.quiet = 0;
        activeHops = idleHops = 0;
        // No large memset. Four new seconds must be captured before the
        // next fit, so every history cell and delay partition is replaced.
        if (monitor) monitor->resetCapture();
    }

    // At playback start also seed the recurrent layers. A live Freeze only
    // selects the held filter. Never replace the speech state mid-phrase.
    bool recall (Correction& profile, bool starting) noexcept
    {
        auto& store = *shared.store;
        if (! store.tryRead()) return false;
        const auto p = store.current.load();
        if (! p.has (tag, channel) || p.epoch != s.epoch || (! starting && ! p.frozen()))
        {
            store.endRead();
            return false;
        }
        const auto* src = store.slots[tag][p.mask (tag) == RoomMonitor::Store::linked ? 0 : channel].data();
        if (starting)
        {
            for (auto& layer : s.bands)
            {
                std::copy_n (src, band, layer.data());
                src += band;
            }
            seed = true;
        }
        else src += 2 * band;
        std::copy_n (src, taps, recallImpulse.data());
        std::memcpy (profile.reference.data(), src + taps, sizeof (Signature));
        store.endRead();
        partition (recallImpulse, profile.kernel, partFft, time.data(), taps);
        if (starting)
        {
            for (auto& buf : s.delays) buf.fill ({});
            for (auto& buf : s.wetDelay) buf.fill (0);
        }
        profile.filtered.fill (0);
        profile.active = true;
        profile.trust = 1.f;
        if (monitor) monitor->progress.store (100);
        return true;
    }

    // Measure incoming audio for the indicator only. Keep the estimator's
    // contiguous waveform, lookahead and fit schedule on the sample clock.
    void trackProgress (const float* input, bool silent) noexcept
    {
        double energy = 0;
        if (! silent)
            for (int i = 0; i < hop && energy < hop * minimumInputPower; ++i)
                energy += double (input[i]) * input[i];
        if (energy < hop * minimumInputPower)
        {
            // Hold through short pauses. After a whole empty window none
            // of the signal counted so far is available for the next fit.
            if (activeHops && ++idleHops == historyHops)
            {
                activeHops = 0;
                monitor->resetCapture();
            }
            return;
        }
        idleHops = 0;
        if (activeHops < firstFit)
        {
            ++activeHops;
            const auto percent = std::min (99, activeHops * 100 / firstFit);
            if (monitor->progress.load (std::memory_order_relaxed) >= 0)
                monitor->progress.store (percent, std::memory_order_relaxed);
        }
    }

    void begin (const float* input, bool learn, bool change, bool render, bool mono) noexcept
    {
        offline = render;
        linked = mono;
        seed = captured = false;
        processed = changed = false;
        s.changes.reset (lookahead + overlap);
        s.changes <<= 1;
        s.changes.set (0, change);
        const bool starting = ! s.enabled && learn;
        if (s.enabled != learn)
        {
            clearProfile (s.inputFrame);
            s.enabled = learn;
        }
        if (change && monitor) monitor->forgetModel (model);
        // Every corrected spectrum covers six hops. Change the filter and
        // the GRUs on the first synthesis window whose LEFT edge is at the
        // cut. Earlier windows finish through normal overlap-add, so no
        // samples before the edit change and the correction exits smoothly.
        if (s.changes[lookahead + overlap])
            clearProfile (s.inputFrame - lookahead - overlap, true);
        if (learn && s.changes.none())
        {
            const auto p = shared.store->current.load();
            const bool frozen = p.frozen() && p.has (tag, channel) && p.epoch == s.epoch;
            if (starting && p.has (tag, channel)) recall (s.oldProfile(), true);
            if (s.frozen != frozen)
            {
                worker.invalidate();
                s.hasBands = false;
                s.frozen = frozen;
                s.pendingFreeze = frozen && ! seed;
            }
        }
        ++s.inputFrame;
        if (! learn) return;
        const auto elapsed = s.inputFrame - s.start;
        if (elapsed >= historyHops && (elapsed - historyHops) % refresh == 0) s.hasBands = false;
        // Large's correction uses 48 hops of future microphone input while
        // the neural prediction trails by 94 or 160. Delay the microphone
        // by the difference. Fast and Wide use all their available preview.
        if (learned) guard.observe (input);
        const int length = lookahead + overlap + 1;
        s.raw = (s.raw + 1) % length;
        std::copy_n (input, hop, s.wetDelay[s.raw].data());
        const int current = (s.raw + length - (lookahead - support)) % length;
        const int previous = (current + length - 1) % length;
        const auto& mic = s.wetDelay[current];
        s.pos = (s.pos + 1) % parts;
        const auto zero = std::all_of (mic.begin(), mic.end(), [] (float x) { return x == 0.f; });
        if (monitor && ! s.oldProfile().active && ! s.incoming().active && s.changes.none())
            trackProgress (input, zero && current == s.raw);
        s.quiet = zero ? std::min (historyHops + support + overlap, s.quiet + 1) : 0;
        if (s.quiet < 2)
        {
            std::copy_n (s.wetDelay[previous].data(), hop, time.data());
            std::copy_n (mic.data(), hop, time.data() + hop);
            partFft.forward (time.data(), s.delays[s.pos].data());
        }
        else if (s.quiet <= parts + 1) s.delays[s.pos].fill ({});
        s.wet = (s.wet + 1) % (lookahead + 1);
    }

    void capture (int64_t frame, const Complex* y, const float* window, RealFFT& fft) noexcept
    {
        if (y)
        {
            fft.inverse (y, time.data());
            for (int i = 0; i < windowSize; ++i)
                s.overlapAdd[i] += time[i] * window[i] * (1.f / (3.f * windowSize));
        }
        if (frame >= overlap)
        {
            // The oldest hop is now complete. Save only the untouched neural
            // waveform. Feeding back the phase correction would bias later fits.
            auto& h = s.history;
            const auto& x = s.wetDelay[(s.raw + 1) % (lookahead + overlap + 1)];
            std::copy_n (x.data(), hop, h.wet.data() + h.next);
            std::copy_n (s.overlapAdd.data(), hop, h.neural.data() + h.next);
            h.next = (h.next + hop) % historySamples;
        }
        std::move (s.overlapAdd.begin() + hop, s.overlapAdd.end(), s.overlapAdd.begin());
        std::fill_n (s.overlapAdd.end() - hop, hop, 0.f);
    }

    void update (int64_t frame) noexcept
    {
        // The next check is handed off on the last fade hop.
        if (s.transition >= 0 && frame >= s.transition + fade)
        {
            if (s.incoming().active)
            {
                s.oldProfile().active = false;
                s.current = 1 - s.current;
            }
            s.transition = -1;
        }
        // Finish a fade already in progress. Hold the last reliable estimate
        // even if the live filter had lost confidence just before the click.
        if (s.pendingFreeze && s.transition < 0 && recall (s.incoming(), false))
        {
            s.transition = frame + overlap;
            s.nextTrust = s.oldProfile().trust;
            s.pendingFreeze = false;
        }
        const auto target = frame + lead;
        const bool verifySeed = s.oldProfile().active && target >= (checkSamples + hop - 1) / hop + margin;
        if (! s.frozen && (s.transition < 0 || target - overlap >= s.transition + fade)
            && (target >= firstFit || verifySeed) && (target - firstFit) % check == 0)
        {
            const bool full = target >= firstFit && (target - firstFit) % refresh == 0;
            // Don't wake a worker to transform a window of digital silence.
            if (s.quiet >= historyHops + support + overlap)
            {
                s.oldProfile().trust = 0;
                // The next window will no longer be contiguous with the
                // previous fit. Do not mix stale rows into its extended history.
                worker.invalidate();
            }
            else if ((full || s.oldProfile().active)
                && ! worker.schedule (s.history, target - overlap, full) && monitor)
                ++monitor->missedFits;
        }
        if (frame == worker.due)
        {
            if (worker.collect (offline))
            {
                auto& result = worker.result;
                if (result.valid)
                {
                    auto& next = s.incoming();
                    next.kernel = result.kernel;
                    next.reference = result.reference;
                    next.filtered.fill (0);
                    next.active = true;
                    next.trust = confidence (result.recent, result.reference);
                    if (s.hasBands && next.trust >= 0.5f && s.changes.none())
                        shared.store->offer (*this, s.epoch, channel, linked, s.bands, result);
                }
                else if (worker.full && ! s.oldProfile().active && monitor && activeHops >= historyHops)
                    monitor->progress.store (-1, std::memory_order_relaxed);
                if (s.oldProfile().active) s.nextTrust = confidence (result.recent, s.oldProfile().reference);
                s.transition = frame + overlap;
            }
            else if (monitor) ++monitor->missedFits;
        }

        if (s.transition >= 0 && frame == s.transition)
        {
            s.oldProfile().trust = s.nextTrust;
            if (s.incoming().active && monitor) monitor->progress.store (100, std::memory_order_relaxed);
        }
    }

    void convolve (Correction& profile) noexcept
    {
        sum.fill ({});
        int index = s.pos;
        for (int p = 0; p < parts; ++p)
        {
            const auto& k = profile.kernel[p];
            const auto& d = s.delays[index];
            for (int j = 0; j <= hop; ++j)
            {
                sum[j].r += k[j].r * d[j].r - k[j].i * d[j].i;
                sum[j].i += k[j].r * d[j].i + k[j].i * d[j].r;
            }
            if (--index < 0) index = parts - 1;
        }
        partFft.inverse (sum.data(), time.data());
        auto& z = profile.filtered;
        std::move (z.begin() + hop, z.end(), z.begin());
        std::copy_n (time.data() + hop, hop, z.end() - hop);
    }

    float agreement (const Complex* y) const noexcept
    {
        const auto& x = s.wetSpectra[(s.wet + 1) % (lookahead + 1)];
        double xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, dd = 0;
        for (int k = 7; k < 193; ++k)
        {
            xx += power (x[k]); yy += power (y[k]); zz += power (estimate[k]);
            xy += dot (x[k], y[k]); yz += dot (y[k], estimate[k]);
            dd += power ({ x[k].r - y[k].r, x[k].i - y[k].i });
        }
        const auto fit = yz / std::max (1.e-12, std::sqrt (yy * zz));
        const auto mic = xy / std::max (1.e-12, std::sqrt (xx * yy));
        const auto change = std::sqrt (dd / std::max (1.e-12, xx));
        if (calibrated)
        {
            // Permit more correction when the neural estimate still closely
            // resembles the microphone. Keep the independent room trust gate.
            const double tolerance = wideFull ? 1.40 : .56;
            return unit ((change - .04) / .18) * unit (fit / .12) * unit (1. + (fit - mic) / tolerance);
        }
        if (learned)
            return unit ((change - .08) / .25) * unit ((fit - .02) / .20) * unit (1. + (fit - mic) / .28);
        return unit ((change - .08) / .25) * unit ((fit - .10) / .40) * unit (1. + (fit - mic) / .14);
    }

    void add (Correction& profile, float fraction, float activity, const Complex* y,
              const float* window, RealFFT& fft) noexcept
    {
        if (! profile.active || s.quiet > parts + 1 + overlap) return;
        convolve (profile); // also prime the five hops preceding a crossfade
        if (! y || fraction <= 0 || activity <= 0 || profile.trust <= 0) return;
        for (int i = 0; i < windowSize; ++i) time[i] = profile.filtered[i] * window[i];
        fft.forward (time.data(), estimate.data());
        const float amount = activity * agreement (y) * profile.trust;
        if (! (amount > 0)) return;
        if (! changed) std::copy_n (y, bins, corrected.begin());
        changed = true;
        for (int k = 0; k < bins; ++k)
        {
            const auto v = y[k], z = estimate[k];
            const float m = std::sqrt (v.r * v.r + v.i * v.i);
            const float a = amount * m / std::max (1.e-12f, std::sqrt (z.r * z.r + z.i * z.i));
            const float r = (1 - amount) * v.r + a * z.r, i = (1 - amount) * v.i + a * z.i;
            float level = m;
            if (learned)
            {
                const auto zm = std::sqrt (z.r*z.r + z.i*z.i);
                level += (amount / phase * magnitude) * (std::min (zm, 1.5f*m) - m);
            }
            const float gain = level / std::max (1.e-12f, std::sqrt (r * r + i * i));
            corrected[k].r += fraction * (gain * r - v.r);
            corrected[k].i += fraction * (gain * i - v.i);
        }
    }

    void apply (const float* wet, Complex* y, const float* window, RealFFT& fft) noexcept
    {
        if (! s.enabled) return;
        if (processed)
        {
            // The second device in a short hardware crossfade sees the same
            // input, timing and pre-hop recurrent state as the first.
            if (y && changed) std::copy_n (corrected.data(), bins, y);
            return;
        }
        processed = true;
        auto& x = s.wetSpectra[s.wet];
        if (wet)
            for (int k = 0; k < int (x.size()); ++k) x[k] = { wet[2*k], wet[2*k + 1] };
        else x.fill ({});
        const int64_t frame = s.inputFrame - 1 - lookahead - s.start;
        if (frame < 0) return;
        capture (frame, y, window, fft);
        update (frame);
        double total = 0;
        if (y) for (int k = 0; k < bins; ++k) total += power (y[k]);
        const float rms = float (std::sqrt (total / bins));
        constexpr float decay = 0.99263369528f; // 0.5 ^ (512 / 48000)
        s.peak = std::max ({ 1.e-10f, rms, s.peak * decay });
        const float threshold = calibrated ? .04f : .0630957f;
        const float width = calibrated ? .14f : (.2511886f - .0630957f);
        const float activity = phase * unit ((rms / s.peak - threshold) / width);
        const float blend = s.incoming().active ? unit (double (frame - s.transition) / fade) : 0.f;
        add (s.oldProfile(), 1 - blend, activity, y, window, fft);
        add (s.incoming(), blend, activity, y, window, fft);
        if (changed)
        {
            s.correctedThrough = frame;
            std::copy_n (corrected.data(), bins, y);
        }
    }

    void finish (float* output) noexcept
    {
        if (! learned || ! s.enabled || ! processed) return;
        const auto completed = s.inputFrame - 1 - lookahead - overlap - extra - s.start;
        if (completed < 0) return;
        const auto index = (s.history.next + historySamples - (extra + 1) * hop) % historySamples;
        guard.apply (output, s.history.neural.data() + index, completed <= s.correctedThrough);
    }
};

RoomLearning::RoomLearning (RoomMonitor* view, int channel) : impl (std::make_unique<Impl> (view, channel))
{
    view->store->prepare (*impl, channel);
}
RoomLearning::~RoomLearning() = default;
void RoomLearning::reset() noexcept
{
    impl->s.inputFrame = 0;
    impl->s.changes = 0;
    impl->s.enabled = false;
    impl->clearProfile (0);
}
void RoomLearning::copyStateFrom (const RoomLearning& other) noexcept
{
    if (impl->tag != other.impl->tag) return;
    impl->s = other.impl->s;
    impl->guard.copyFrom (other.impl->guard);
    impl->worker.fork (other.impl->worker);
}
bool RoomLearning::acceptsBandSize (size_t elements) const noexcept
{
    return elements == static_cast<size_t> (impl->band);
}
void RoomLearning::beginHop (const float* input, bool learn, bool change, bool offline, bool linked) noexcept
{
    impl->begin (input, learn, change, offline, linked);
}
bool RoomLearning::clearBands() const noexcept { return impl->s.changes[impl->lookahead + overlap]; }
void RoomLearning::finishHop (float* output) noexcept { impl->finish (output); }
const float* RoomLearning::initialBand (int layer) const noexcept
{
    return impl->seed ? impl->s.bands[layer].data() : nullptr;
}
bool RoomLearning::captureDue() const noexcept
{
    const auto& s = impl->s;
    const auto elapsed = s.inputFrame - s.start;
    return s.enabled && ! s.frozen && ! impl->captured && elapsed >= historyHops && (elapsed - historyHops) % refresh == 0;
}
void RoomLearning::captureBands (const float* a, const float* b) noexcept
{
    auto& s = impl->s;
    std::copy_n (a, impl->band, s.bands[0].begin());
    std::copy_n (b, impl->band, s.bands[1].begin());
    s.hasBands = impl->captured = true;
}
void RoomLearning::processFrame (const float* wet, Complex* y, const float* w, RealFFT& fft) noexcept
{
    impl->apply (wet, y, w, fft);
}
}
