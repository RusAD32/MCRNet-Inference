#pragma once
#include "MCRNetBackend.h"
#include <openvino/openvino.hpp>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace dereverb
{
// One per shared CPU graph. No host or audio buffer ownership. Each channel
// binds its own requests to its existing recurrent banks and FFT buffers.
class OpenVinoPool {
    using Clock = CpuSharing::Clock;
    using Requests = std::array<ov::InferRequest, 2>;
public:
    struct Channel {
        OpenVinoPool& pool;
        std::shared_ptr<CpuSharing> engine;
        std::function<Requests(ov::CompiledModel&)> bind;
        Requests slots[2];
        std::atomic<unsigned> epoch{0}; // Odd while inside infer().

        Channel(OpenVinoPool& p, std::shared_ptr<CpuSharing> e, decltype(bind) b)
            : pool(p), engine(std::move(e)), bind(std::move(b)) { pool.add(this); }
        ~Channel() { pool.remove(this); }
        void infer(int bank) {
            // Single reader per channel. Sequential consistency orders entry
            // against publication and reclamation on the maintenance thread.
            const auto before = epoch.load();
            epoch.store(before + 1);
            struct Exit {
                std::atomic<unsigned>& counter;
                unsigned value;
                ~Exit() { counter.store(value); }
            } exit{epoch, before + 2};
            slots[pool.active.load()][bank].infer();
        }
    };

    OpenVinoPool(ov::CompiledModel& initial, int limit, std::function<ov::CompiledModel(int)> build)
        : model(initial), maxStreams(limit), compile(std::move(build)) {}
    ~OpenVinoPool() {
        { std::lock_guard lock(mutex); stopping = true; }
        wake.notify_one();
        if (worker.joinable()) worker.join();
    }

private:
    ov::CompiledModel& model;
    const int maxStreams;
    std::function<ov::CompiledModel(int)> compile;
    std::atomic<int> active{0};
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    std::vector<Channel*> channels;
    int requested = 1, actual = 1;
    bool stopping = false, changed = false;
    Clock::time_point lastChange{};

    void membershipChanged() {
        lastChange = Clock::now();
        changed = true;
        wake.notify_one();
    }
    void add(Channel* c) {
        std::lock_guard lock(mutex);
        c->slots[active.load()] = c->bind(model);
        c->engine->streams.store(actual);
        if (!worker.joinable() && !channels.empty() && channels.front()->engine != c->engine)
            worker = std::thread([this] { run(); });
        channels.push_back(c);
        membershipChanged();
    }
    void remove(Channel* c) {
        std::lock_guard lock(mutex);
        std::erase(channels, c);
        membershipChanged();
    }
    int target() const {
        // Count prepared instances, never stereo channels.
        int count = 0;
        for (auto it = channels.begin(); it != channels.end(); ++it) {
            if (std::none_of(channels.begin(), it, [&](auto* c) { return c->engine == (*it)->engine; }))
                ++count;
            if (count > 8) break;
        }
        return std::min(maxStreams, count < 2 ? 1 : count == 2 ? 2 : count <= 8 ? 4 : 8);
    }
    bool idle() const {
        using namespace std::chrono_literals;
        const auto now = Clock::now();
        if (now - lastChange < 500ms) return false;
        for (auto* c : channels)
            if ((c->epoch.load() & 1u) || c->engine->lastActive.load() > (now - 1s).time_since_epoch().count())
                return false;
        return true;
    }
    void run() {
        using namespace std::chrono_literals;
        std::unique_lock lock(mutex);
        while (!stopping) {
            wake.wait(lock, [&] { return stopping || changed; });
            if (stopping) return;
            const auto next = target();
            if (channels.empty() || next == requested) { changed = false; continue; }
            if (!idle()) { wake.wait_for(lock, 150ms); continue; }
            const int old = active.load(), slot = 1 - old;
            try {
                // Compile without holding the membership lock. A seek, a new
                // instance or resumed playback can invalidate this proposal.
                lock.unlock();
                auto candidate = compile(next);
                const int streams = candidate.get_property(ov::num_streams);
                lock.lock();
                if (stopping || channels.empty() || target() != next || !idle()) continue;
                for (auto* c : channels) c->slots[slot] = c->bind(candidate);
                if (!idle()) {
                    for (auto* c : channels) c->slots[slot] = {};
                    continue;
                }
                std::swap(model, candidate);
                requested = next;
                actual = streams;
                active.store(slot);
                changed = false;
                for (auto* c : channels) {
                    c->engine->streams.store(actual);
                    c->engine->resizeFailed.store(false);
                    // A callback that entered before publication may still
                    // reference the old slot. Only this worker ever waits.
                    const auto epoch = c->epoch.load();
                    if (epoch & 1u)
                        while (c->epoch.load() == epoch) std::this_thread::sleep_for(1ms);
                    c->slots[old] = {};
                }
            } catch (...) {
                if (!lock.owns_lock()) lock.lock();
                for (auto* c : channels) {
                    c->slots[slot] = {};
                    c->engine->resizeFailed.store(true);
                }
                // Keep the working graph. Retry on the next membership change.
                changed = target() != next;
            }
        }
    }
};
}
