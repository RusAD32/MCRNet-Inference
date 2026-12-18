#include "StreamingEngine.h"
#include "RoomLearning.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace dereverb
{
StreamingEngine::Queue::Queue (int count, int minimumPackets)
    : capacity (std::bit_ceil (static_cast<uint32_t> (std::max (64, minimumPackets)))), packets (capacity)
{
    for (auto& packet : packets) packet.audio.resize (static_cast<std::size_t> (count));
}
StreamingEngine::Packet* StreamingEngine::Queue::beginWrite() noexcept
{
    const auto w = write.load (std::memory_order_relaxed);
    if (w - read.load (std::memory_order_acquire) >= capacity) return nullptr;
    return &packets[w & (capacity - 1)];
}
void StreamingEngine::Queue::endWrite() noexcept { write.fetch_add (1, std::memory_order_release); }
StreamingEngine::Packet* StreamingEngine::Queue::beginRead() noexcept
{
    const auto r = read.load (std::memory_order_relaxed);
    if (r == write.load (std::memory_order_acquire)) return nullptr;
    return &packets[r & (capacity - 1)];
}
void StreamingEngine::Queue::endRead() noexcept { read.fetch_add (1, std::memory_order_release); }

StreamingEngine::StreamingEngine (Factory factory, int channels, bool startWorker, int maximumBlockSamples,
                                  int minimumSchedulingSamples, bool runSynchronously, RoomMonitor* monitor)
    : backends ([&]
      {
          if (channels < 1 || channels > 2) throw std::runtime_error ("Only mono/stereo layouts are supported");
          std::vector<std::unique_ptr<EnhancementBackend>> result;
          for (int i = 0; i < channels; ++i) result.push_back (factory());
          return result;
      }()),
      synchronous (runSynchronously), allowEarlySubmit (startWorker && runSynchronously),
      channelCount (channels), hop (backends.front()->info().hopSize),
      // Even inline inference can emit a hop only after its input is collected.
      latency (synchronous ? backends.front()->info().intrinsicLatency + hop
               : ((backends.front()->info().intrinsicLatency
                 + std::max ({ backends.front()->info().schedulingAllowance, maximumBlockSamples,
                               minimumSchedulingSamples }) + hop - 1) / hop) * hop),
      paddingHops ((latency - backends.front()->info().intrinsicLatency) / hop),
      inputQueue (channels * hop, paddingHops + 8), outputQueue (channels * hop, paddingHops + 8),
      inputHop (static_cast<std::size_t> (channels * hop)),
      outputHop (inputHop.size()), dryDelay (static_cast<std::size_t> (channels * latency)),
      lastCorrection (static_cast<std::size_t> (channels)), transitionAnchor (lastCorrection.size()),
      transitionSamples (std::max (1, backends.front()->info().sampleRate / 500))
{
    if (hop <= 0 || paddingHops < 1
        || backends.front()->info().intrinsicLatency % hop != 0)
        throw std::runtime_error ("Backend latency must be expressed in whole hops");
    roomMonitor = monitor;
    dualMonoLinked = channelCount == 2 && (! monitor || ! monitor->separateChannels())
        && backends[1]->copyStateFrom (*backends[0]);
    if (monitor)
        for (int ch = 0; ch < channels; ++ch)
            rooms.push_back (std::make_unique<RoomLearning> (monitor, ch));
    if (startWorker && ! synchronous)
        worker = std::thread ([this]
        {
            while (! stopping.load (std::memory_order_acquire))
            {
                const auto generation = workGeneration.load (std::memory_order_acquire);
                processPending();
                if (! stopping.load (std::memory_order_acquire))
                    workGeneration.wait (generation, std::memory_order_acquire);
            }
        });
}

StreamingEngine::~StreamingEngine()
{
    finishFinalHop();
    stopping.store (true, std::memory_order_release);
    wakeWorker();
    if (worker.joinable()) worker.join();
}

void StreamingEngine::finishFinalHop() noexcept
{
    if (! finalHopPending) return;
    backends.front()->waitForFinalHop();
    finalHopPending = false;
}

void StreamingEngine::wakeWorker() noexcept
{
    workGeneration.fetch_add (1, std::memory_order_release);
    workGeneration.notify_one();
}

void StreamingEngine::requestRoomChange (int delay) noexcept
{
    const auto epoch = resetRequests.load (std::memory_order_acquire);
    if (roomEpoch != epoch) roomChanges = 0;
    roomEpoch = epoch;
    const auto position = audioEpoch == epoch ? hopPosition : 0;
    // Round up so an edit inside a hop cannot modify the preceding samples.
    const auto ahead = (position + delay + hop - 1) / hop;
    roomChanges |= uint64_t { 1 } << std::clamp (ahead, 0, 63);
}

std::string StreamingEngine::error() const
{
    const std::lock_guard lock (errorMutex);
    return errorMessage;
}

void StreamingEngine::processPending()
{
    std::unique_lock lock (processingMutex, std::defer_lock);
    if (! synchronous) lock.lock();
    if (failed.load()) return;
    try
    {
        while (! stopping.load())
        {
            auto* in = inputQueue.beginRead();
            auto* out = outputQueue.beginWrite();
            if (in == nullptr || out == nullptr) break;
            if (in->epoch < resetRequests.load (std::memory_order_acquire))
            {
                inputQueue.endRead();
                continue;
            }
            if (in->sequence != nextWorkerSequence || workerEpoch != in->epoch)
            {
                for (auto& backend : backends) backend->reset();
                for (auto& room : rooms) room->reset();
                dualMonoLinked = channelCount == 2 && (! in->learn || ! roomMonitor || ! roomMonitor->separateChannels())
                    && backends[1]->copyStateFrom (*backends[0]);
            }
            workerEpoch = in->epoch;
            nextWorkerSequence = in->sequence + 1;
            const auto begin = std::chrono::steady_clock::now();
            if (dualMonoLinked && ((in->learn && roomMonitor && roomMonitor->separateChannels())
                || std::memcmp (in->audio.data(), in->audio.data() + hop,
                               static_cast<std::size_t> (hop) * sizeof (float)) != 0))
            {
                // Right has skipped all identical input since reset. Fork the
                // *pre-hop* state before either network sees the first stereo
                // difference, preserving both channels' full histories.
                if (! backends[1]->copyStateFrom (*backends[0]))
                    throw std::runtime_error ("Could not fork dual-mono model state");
                if (! rooms.empty()) rooms[1]->copyStateFrom (*rooms[0]);
                dualMonoLinked = false;
            }
            for (int ch = 0; ch < (dualMonoLinked ? 1 : channelCount); ++ch)
            {
                const auto index = static_cast<std::size_t> (ch);
                auto* room = rooms.empty() ? nullptr : rooms[index].get();
                const auto* input = in->audio.data() + ch * hop;
                if (room) room->beginHop (input, in->learn, in->change, in->offline, dualMonoLinked || channelCount == 1);
                backends[index]->processRoomHop (input, out->audio.data() + ch * hop, room);
                if (room) room->finishHop (out->audio.data() + ch * hop);
            }
            if (dualMonoLinked)
                std::copy_n (out->audio.data(), hop, out->audio.data() + hop);
            const auto ms = std::chrono::duration<double, std::milli> (
                std::chrono::steady_clock::now() - begin).count();
            const auto budgetMs = 1000.0 * hop / backends.front()->info().sampleRate;
            load.store (0.95 * load.load() + 0.05 * ms / budgetMs);
            maxHopMs.store (std::max (maxHopMs.load(), ms));
            out->sequence = in->sequence;
            out->epoch = in->epoch;
            outputQueue.endWrite();
            inputQueue.endRead();
        }
    }
    catch (const std::exception& e)
    {
        const std::lock_guard errorLock (errorMutex);
        errorMessage = e.what();
        failed.store (true);
    }
    catch (...)
    {
        const std::lock_guard errorLock (errorMutex);
        errorMessage = "Unknown inference error";
        failed.store (true);
    }
}

void StreamingEngine::selectOutput (bool offline) noexcept
{
    validOutput = false;
    const auto wanted = timelineHop - paddingHops;
    if (wanted < 0 || failed.load()) return;
    while (auto* packet = outputQueue.beginRead())
    {
        if (packet->epoch < audioEpoch)
        {
            outputQueue.endRead();
            if (! offline) wakeWorker();
            continue;
        }
        if (packet->epoch > audioEpoch) break;
        if (packet->sequence > wanted) break;
        if (packet->sequence == wanted)
        {
            std::copy (packet->audio.begin(), packet->audio.end(), outputHop.begin());
            validOutput = true;
        }
        outputQueue.endRead();
        if (! offline) wakeWorker(); // Freeing a full output queue can unblock pending work.
        if (validOutput) break;
    }
    // Deadlines use the original input sequence: late output is discarded,
    // never played late. Fallback is always the latency-aligned dry signal.
    if (! validOutput) misses.fetch_add (1, std::memory_order_relaxed);
}

void StreamingEngine::process (float* const* audio, int samples, float strength,
                               float gain, bool offline, float cleanLevel, float reverbLevel,
                               SignalPeaks* peaks, bool liveBypass) noexcept
{
    finishFinalHop();
    const auto requestedEpoch = resetRequests.load (std::memory_order_acquire);
    if (audioEpoch != requestedEpoch)
    {
        audioEpoch = requestedEpoch;
        std::fill (dryDelay.begin(), dryDelay.end(), 0.0f);
        std::fill (inputHop.begin(), inputHop.end(), 0.0f);
        std::fill (outputHop.begin(), outputHop.end(), 0.0f);
        hopPosition = dryPosition = 0;
        timelineHop = 0;
        validOutput = false;
        haveReachedOutputTimeline = false;
        transitionRemaining = 0;
        std::fill (lastCorrection.begin(), lastCorrection.end(), 0.0f);
        std::fill (transitionAnchor.begin(), transitionAnchor.end(), 0.0f);
    }
    const bool processInline = synchronous || offline;
    strength = std::clamp (strength, 0.0f, 1.0f);
    for (int n = 0; n < samples; ++n)
    {
        if (hopPosition == 0)
        {
            const auto previouslyValid = validOutput;
            selectOutput (processInline);
            if (haveReachedOutputTimeline && validOutput != previouslyValid)
            {
                std::copy (lastCorrection.begin(), lastCorrection.end(), transitionAnchor.begin());
                transitionRemaining = transitionSamples;
            }
            haveReachedOutputTimeline = haveReachedOutputTimeline || validOutput || timelineHop >= paddingHops;
        }
        smoothedStrength += std::clamp (strength - smoothedStrength, -1.0f / 480.0f, 1.0f / 480.0f);
        smoothedClean += std::clamp (cleanLevel - smoothedClean, -1.0f / 480.0f, 1.0f / 480.0f);
        smoothedReverb += std::clamp (reverbLevel - smoothedReverb, -1.0f / 480.0f, 1.0f / 480.0f);
        dryMix += std::clamp ((liveBypass ? 1.f : 0.f) - dryMix, -1.f / 480.f, 1.f / 480.f);
        smoothedGain += 0.002f * (gain - smoothedGain);
        for (int ch = 0; ch < channelCount; ++ch)
        {
            const auto dryIndex = static_cast<std::size_t> (ch * latency + dryPosition);
            const auto hopIndex = static_cast<std::size_t> (ch * hop + hopPosition);
            const auto input = std::isfinite (audio[ch][n]) ? audio[ch][n] : 0.0f;
            inputHop[hopIndex] = input;
            const auto dry = dryDelay[dryIndex];
            dryDelay[dryIndex] = input;
            const auto channel = static_cast<std::size_t> (ch);
            auto correction = validOutput ? outputHop[hopIndex] - dry : 0.0f;
            if (transitionRemaining > 0)
            {
                // Retain the last applied correction while fading to dry;
                // fading a correction already replaced by zero still clicks.
                // Recovery crossfades to the correctly aligned current output.
                const auto amount = static_cast<float> (transitionSamples - transitionRemaining + 1)
                                  / static_cast<float> (transitionSamples);
                correction = transitionAnchor[channel] * (1.0f - amount) + correction * amount;
            }
            lastCorrection[channel] = correction;
            const auto clean = dry + smoothedStrength * correction;
            const auto reverb = dry - clean;
            if (peaks != nullptr) peaks->observe (input, clean, reverb);
            // Bypass the whole stage including stem levels, preserving inference and metering.
            const auto result = (smoothedClean * clean + smoothedReverb * reverb) * smoothedGain;
            audio[ch][n] = dryMix == 0.f ? result : std::lerp (result, dry, dryMix);
        }
        if (transitionRemaining > 0) --transitionRemaining;
        if (++dryPosition == latency) dryPosition = 0;
        if (++hopPosition == hop)
        {
            if (! failed.load())
            {
                if (auto* packet = inputQueue.beginWrite())
                {
                    packet->sequence = timelineHop;
                    packet->epoch = audioEpoch;
                    packet->learn = learnRoom;
                    packet->change = roomEpoch == audioEpoch && (roomChanges & 1u) != 0;
                    packet->offline = offline;
                    std::copy (inputHop.begin(), inputHop.end(), packet->audio.begin());
                    inputQueue.endWrite();
                }
                else drops.fetch_add (1, std::memory_order_relaxed);
                if (! processInline) wakeWorker();
                else
                {
                    // This output is first consumed by the following call.
                    // The packet holds a copy of the input, never a host
                    // buffer pointer. A busy device just runs inline.
                    if (allowEarlySubmit && ! offline && n + 1 == samples)
                        finalHopPending = backends.front()->tryStartFinalHop (
                            [] (void* context) noexcept { static_cast<StreamingEngine*> (context)->processPending(); }, this);
                    if (! finalHopPending) processPending();
                }
            }
            roomChanges >>= 1;
            ++timelineHop;
            hopPosition = 0;
        }
    }
}
}
