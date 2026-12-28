// include/basalt/core/send_stats.hpp - opt-in real-timing record of the window's SEND side.  Where the drain wait
// says "the host sat here", the send side says what the host was doing to make that wait necessary: pushing the
// expert plan and doorbell flags to the graph, and how much expert work each window actually sends.
//
// Three families, one per question the drain left open:
//   feed   - the CPU's per-layer doorbell feed: from the moment the layer's ring is observed to the moment its flag
//            is raised.  The span is the host's whole send for the layer - the CPU expert pool computation, plan
//            publication and (solo path) the PLE gather - not just the flag raise.  If it is large the GPU's spin
//            kernel is idle waiting on the host, i.e. the GPU is stalling on us.  A duration histogram plus
//            mean/min/max.
//   exec   - the window's GPU stream span, event-timed: an event recorded just before the window graph is launched
//            and one just after the last piece of window work is queued, elapsed once the stream has drained.  This
//            is the stream-ordered time between the two events; it can include GPU idle periods and spin-wait
//            activity, so it is NOT exclusive GPU compute time.  It still separates "the GPU was running the window"
//            from "the host waited", which the wall-clock drain cannot do on its own.
//   expert - the expert-cache send volume each window publishes: entries, VRAM-resident groups and PCIe-staged
//            groups summed over the window's layers.  The volume of expert work sent to the GPU (the PCIe groups are
//            the ones staged over the bus).  Elastic-KV/expert-cache churn itself is a serve-side (session-pool)
//            event and is not wired into this window hot path.
//
// Coverage: feed and expert are recorded only for host-planned windows.  When a window plans its experts on the
// device (ar_on, the zero-doorbell graph), the host computes no plan, so there is no feed latency or expert volume to
// record without the GPU-to-host sync this collector deliberately avoids; such windows still contribute their exec
// span and window count.  ar_on is a per-session setting, so a run is uniformly host-planned or device-planned and
// the expert denominators are never mixed across the two.
//
// Hot-path rules follow window_clock.hpp: thread-local plain adds, no locks, no allocations, no per-window syscall.
// The window path pays one bool check per recorded sample while the collector is off; the clock reads, the event
// records and the dump only run when --send-stats is set.  Each owning thread accumulates and dumps its own samples
// (log lines never interleave, so several threads' lines stay readable).
//
// Reporting is interval-based: every kDumpEvery completed windows the accumulators are summed, logged and reset, so
// each line covers the windows since the previous one.  No window is discarded as warmup - recording starts with the
// first - and a reader who wants steady-state numbers skips the opening windows (first touches and pipeline fill)
// themselves.  A window whose terminal drain fails is the exception: its GPU span never completes, so it yields no
// exec sample and is not counted among the interval's windows.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

namespace basalt::core::send_stats {

/// Opt-in: --send-stats, applied before any work starts.  Off costs the window path one bool check per sample.
inline bool enabled() {
    return basalt::core::diagnostics().send_stats;
}

/// Emit a summary every this many completed windows.
inline constexpr int64_t kDumpEvery = 256;

/// Feed-duration buckets in microseconds: [0,25), [25,50), [50,100), [100,250), [250,500), [500,inf).  The CPU's
/// per-layer doorbell feed is host work, so the interesting range is tens to hundreds of microseconds.
inline constexpr int64_t kFeedBuckets[] = {25, 50, 100, 250, 500};
inline constexpr int kFeedNumBuckets = 6;

/// Exec-duration buckets in microseconds: [0,500), [500,1000), [1000,2000), [2000,4000), [4000,8000), [8000,inf).
/// A window's GPU execution is milliseconds, so the buckets are chosen around that range.
inline constexpr int64_t kExecBuckets[] = {500, 1000, 2000, 4000, 8000};
inline constexpr int kExecNumBuckets = 6;

/// Per-instance exec event state: one owner's event pair and window-measurement lifecycle.  Each owning Verifier
/// has one, and the pair is created on that verifier's device (the exec call sites run under OnDevice), so
/// tensor-parallel peers sharing a host thread each record and resolve their own events instead of overwriting
/// the other's in-flight measurement.  The sample accumulators they feed stay thread-local; only the event state
/// is per-instance.  Released with the owner via exec_release.
struct ExecEvents {
    cudaEvent_t a = nullptr;     // recorded just before the graph launch
    cudaEvent_t b = nullptr;     // recorded after the last queued window work
    bool active = false;         // an exec_begin has run and is awaiting exec_resolve
    bool a_recorded = false;     // event A was recorded for the current window
    bool b_recorded = false;     // event B was recorded for the current window
};

namespace detail {

// feed: the CPU's per-layer doorbell send latency (ring observed -> flag raised).
inline thread_local int64_t feed_recorded = 0;    // layers counted in the current report interval
inline thread_local int64_t feed_sum_ns = 0;
inline thread_local int64_t feed_min_ns = -1;
inline thread_local int64_t feed_max_ns = 0;
inline thread_local int64_t feed_hist[kFeedNumBuckets] = {};

// exec: the window's GPU stream span (event-timed launch -> end of queued work).
inline thread_local int64_t exec_recorded = 0;    // windows counted in the current report interval
inline thread_local int64_t exec_dropped = 0;     // windows whose measurement failed (event record/sync/elapsed)
inline thread_local int64_t exec_sum_ns = 0;
inline thread_local int64_t exec_min_ns = -1;
inline thread_local int64_t exec_max_ns = 0;
inline thread_local int64_t exec_hist[kExecNumBuckets] = {};

// expert: the expert-cache send volume published per window.
inline thread_local int64_t expert_entries_sum = 0;   // total expert entries the GPU computes
inline thread_local int64_t expert_vram_sum = 0;      // VRAM-resident groups
inline thread_local int64_t expert_pcie_sum = 0;      // groups staged over PCIe (the bus send)
inline thread_local int64_t expert_layers = 0;       // layers the plan volume was summed over

// window framing: one exec sample and one expert-volume sum per window.
inline thread_local int64_t windows = 0;            // completed windows (lifetime: the dump cadence)
inline thread_local int64_t interval_windows = 0;   // completed windows in the current report interval (reset on dump)

// Monotonic seconds since the steady epoch, stamping the dump lines below.  The dump records when things happened,
// so it reads the steady clock, whose stamps never jump the way a wall-clock reading can.
inline int64_t mono_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int feed_bucket(int64_t us) {
    int b = 0;
    while (b < kFeedNumBuckets - 1 && us >= kFeedBuckets[b]) ++b;
    return b;
}

inline int exec_bucket(int64_t us) {
    int b = 0;
    while (b < kExecNumBuckets - 1 && us >= kExecBuckets[b]) ++b;
    return b;
}

}  // namespace detail

/// Record one layer's CPU doorbell feed latency: the host time from observing the layer's ring to raising its flag
/// (nanoseconds).  The span is the host's whole send for the layer - the CPU expert pool computation, plan
/// publication and (solo path) the PLE gather - not just the flag raise.  The GPU's spin kernel idles for exactly
/// this long between the ring and the flag.  Call sites gate it on enabled().
inline void feed_layer(int64_t feed_ns) {
    using namespace detail;
    ++feed_recorded;
    feed_sum_ns += feed_ns;
    if (feed_min_ns < 0 || feed_ns < feed_min_ns) feed_min_ns = feed_ns;
    if (feed_ns > feed_max_ns) feed_max_ns = feed_ns;
    ++feed_hist[feed_bucket(feed_ns / 1000)];
}

/// Begin event-timing the window's GPU execution on the owner's stream.  Records event A just before the window
/// graph is launched.  Creates the owner's event pair lazily on first use, on the device current at this call
/// (the call sites run under OnDevice).  `st` is the owner's per-instance event state.  Call sites gate it on
/// enabled().
inline void exec_begin(ExecEvents& st, cudaStream_t s) {
    using namespace detail;
    // a previous window's measurement was left open (exec_end never ran): count it dropped, then start fresh
    if (st.active && !st.b_recorded) ++exec_dropped;
    st.a_recorded = false;
    st.b_recorded = false;
    st.active = false;
    if (!st.a) {
        if (cudaEventCreate(&st.a) != cudaSuccess) { st.a = nullptr; ++exec_dropped; return; }
        if (cudaEventCreate(&st.b) != cudaSuccess) {
            cudaEventDestroy(st.a);
            st.a = nullptr;
            st.b = nullptr;
            ++exec_dropped;
            return;
        }
    }
    if (cudaEventRecord(st.a, s) != cudaSuccess) { ++exec_dropped; return; }
    st.a_recorded = true;
    st.active = true;
}

/// End event-timing: record event B on the owner's stream after the last piece of window work is queued (the
/// sampling rows, if any).  Call after all window work is queued, before the terminal drain.  Call sites gate it
/// on enabled().
inline void exec_end(ExecEvents& st, cudaStream_t s) {
    using namespace detail;
    if (!st.active || !st.b) return;
    if (cudaEventRecord(st.b, s) != cudaSuccess) {
        st.active = false;   // B never recorded: invalidate this window's measurement, never leave it active
        ++exec_dropped;
        return;
    }
    st.b_recorded = true;
}

/// Resolve the window's GPU execution time: elapsed between the owner's events A and B.  Call after the terminal
/// drain has returned (the stream is idle, so both events are complete).  Accumulates one exec sample per window
/// into the thread-local exec accumulators.  Call sites gate it on enabled().
inline void exec_resolve(ExecEvents& st) {
    using namespace detail;
    if (!st.active) return;   // the measurement was invalidated (or never started): nothing to resolve
    st.active = false;
    if (!st.a_recorded || !st.b_recorded) { ++exec_dropped; return; }   // never resolve unrecorded events
    if (cudaEventSynchronize(st.b) != cudaSuccess) { ++exec_dropped; return; }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, st.a, st.b) != cudaSuccess) { ++exec_dropped; return; }
    const int64_t ns = static_cast<int64_t>(static_cast<double>(ms) * 1e6);
    ++exec_recorded;
    exec_sum_ns += ns;
    if (exec_min_ns < 0 || ns < exec_min_ns) exec_min_ns = ns;
    if (ns > exec_max_ns) exec_max_ns = ns;
    ++exec_hist[exec_bucket(ns / 1000)];
}

/// Release the owner's event pair.  Called from the owner's destructor under its device, so repeated verifier
/// init/teardown neither leaks events nor leaves a dead owner's events behind.  Safe when the collector was off
/// or no window ran (the events were never created).
inline void exec_release(ExecEvents& st) {
    if (st.a) cudaEventDestroy(st.a);
    if (st.b) cudaEventDestroy(st.b);
    st.a = nullptr;
    st.b = nullptr;
    st.active = false;
    st.a_recorded = false;
    st.b_recorded = false;
}

/// Record one layer's published expert-plan send volume: the VRAM-resident group count, the total expert-entry
/// count, and the PCIe-staged group count (the sink's counts).  Summed over the window and reported as means.  Call
/// sites gate it on enabled() and read sink_.counts after the plan is published.
/// Every window contributes (the collector drops nothing); window_end divides by the interval's window count, so
/// the means cover the interval.
inline void expert_plan(int64_t vram_groups, int64_t entries, int64_t pcie_groups) {
    using namespace detail;
    expert_vram_sum += vram_groups;
    expert_entries_sum += entries;
    expert_pcie_sum += pcie_groups;
    ++expert_layers;
}

/// Close the window: bump the window counter and, every kDumpEvery windows, emit the feed / exec / expert summary
/// lines for that interval through log.hpp, then reset the interval accumulators.  Call once per window after the
/// terminal drain.  Call sites gate it on enabled().
inline void window_end() {
    using namespace detail;
    ++windows;
    ++interval_windows;   // this completed window belongs to the current report interval
    if (windows % kDumpEvery != 0) return;

    if (feed_recorded > 0) {
        const double mean_us = static_cast<double>(feed_sum_ns) / static_cast<double>(feed_recorded) / 1e3;
        log::info("basalt send-feed",
                  "mono_s=%lld recorded=%lld feed_us mean=%.1f min=%.1f max=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                  static_cast<long long>(mono_seconds()), static_cast<long long>(feed_recorded), mean_us,
                  feed_min_ns >= 0 ? static_cast<double>(feed_min_ns) / 1e3 : 0.0,
                  static_cast<double>(feed_max_ns) / 1e3,
                  static_cast<long long>(feed_hist[0]), static_cast<long long>(feed_hist[1]),
                  static_cast<long long>(feed_hist[2]), static_cast<long long>(feed_hist[3]),
                  static_cast<long long>(feed_hist[4]), static_cast<long long>(feed_hist[5]));
    }
    if (exec_recorded > 0 || exec_dropped > 0) {
        const double mean_us = exec_recorded > 0
            ? static_cast<double>(exec_sum_ns) / static_cast<double>(exec_recorded) / 1e3 : 0.0;
        log::info("basalt send-exec",
                  "mono_s=%lld recorded=%lld dropped=%lld stream_span_us mean=%.1f min=%.1f max=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                  static_cast<long long>(mono_seconds()), static_cast<long long>(exec_recorded),
                  static_cast<long long>(exec_dropped), mean_us,
                  exec_recorded > 0 && exec_min_ns >= 0 ? static_cast<double>(exec_min_ns) / 1e3 : 0.0,
                  static_cast<double>(exec_max_ns) / 1e3,
                  static_cast<long long>(exec_hist[0]), static_cast<long long>(exec_hist[1]),
                  static_cast<long long>(exec_hist[2]), static_cast<long long>(exec_hist[3]),
                  static_cast<long long>(exec_hist[4]), static_cast<long long>(exec_hist[5]));
    }
    if (expert_layers > 0) {
        const double win_count = static_cast<double>(interval_windows);
        log::info("basalt send-expert",
                  "mono_s=%lld windows=%.0f layers=%.0f entries/win=%.1f vram_groups/win=%.1f pcie_groups/win=%.1f",
                  static_cast<long long>(mono_seconds()), win_count,
                  static_cast<double>(expert_layers),
                  static_cast<double>(expert_entries_sum) / win_count,
                  static_cast<double>(expert_vram_sum) / win_count,
                  static_cast<double>(expert_pcie_sum) / win_count);
    }

    // the interval is reported: reset its accumulators.  windows is a lifetime counter and is not reset.
    feed_recorded = 0;
    feed_sum_ns = 0;
    feed_min_ns = -1;
    feed_max_ns = 0;
    for (int i = 0; i < kFeedNumBuckets; ++i) feed_hist[i] = 0;
    exec_recorded = 0;
    exec_dropped = 0;
    exec_sum_ns = 0;
    exec_min_ns = -1;
    exec_max_ns = 0;
    for (int i = 0; i < kExecNumBuckets; ++i) exec_hist[i] = 0;
    expert_entries_sum = 0;
    expert_vram_sum = 0;
    expert_pcie_sum = 0;
    expert_layers = 0;
    interval_windows = 0;
}

}  // namespace basalt::core::send_stats