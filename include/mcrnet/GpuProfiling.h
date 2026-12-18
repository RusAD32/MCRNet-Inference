#pragma once
#if defined(DEREVERB_GPU_PROFILING)
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ostream>
namespace dereverb::profiling {
enum Stage { window, fftForward, pack, mutexWait, ortRun, unpack, fftInverse, overlapAdd, checkpoint, count };
inline std::atomic<bool> enabled{false};
inline std::array<std::atomic<uint64_t>,count> nanoseconds{},calls{};
inline const char* names[]{"window","fft_forward","pack","session_mutex_wait","inference_pipeline","unpack","fft_inverse","overlap_add","cpu_checkpoint"};
inline void reset(){for(int i=0;i<count;++i){nanoseconds[i].store(0);calls[i].store(0);}}
struct Scope {
 Stage stage;bool active;std::chrono::steady_clock::time_point start;
 explicit Scope(Stage s):stage(s),active(enabled.load(std::memory_order_relaxed)){if(active)start=std::chrono::steady_clock::now();}
 ~Scope(){if(active){const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();nanoseconds[stage].fetch_add(static_cast<uint64_t>(ns),std::memory_order_relaxed);calls[stage].fetch_add(1,std::memory_order_relaxed);}}
};
inline void json(std::ostream& out){out<<"{";for(int i=0;i<count;++i){if(i)out<<",";out<<"\""<<names[i]<<"\":{\"calls\":"<<calls[i].load()<<",\"ms\":"<<nanoseconds[i].load()/1.e6<<"}";}out<<"}";}
}
#define DEREVERB_PROFILE_JOIN_(a,b) a##b
#define DEREVERB_PROFILE_JOIN(a,b) DEREVERB_PROFILE_JOIN_(a,b)
#define DEREVERB_PROFILE_SCOPE(stage) ::dereverb::profiling::Scope DEREVERB_PROFILE_JOIN(profileScope,__LINE__)(::dereverb::profiling::stage)
#else
#define DEREVERB_PROFILE_SCOPE(stage) ((void)0)
#endif
