// tests/models/qwen4exp/kernels/qsa_scorer_bench.cu - a minimal harness that runs the PRODUCTION block scorer
// (block_scores_seg_kernel) at a configurable context AND a configurable grid.x, so its parallelism scaling and ncu
// attribution can be measured directly.
//
// This is NOT a parity test: the buffers are synthetic (zeroed) and there is no reference to compare against - only
// the read pattern and the timing matter. It reproduces the live batch shape (a window of nq rows split across nslots
// slots, each row scoring its slot's pooled indexer keys for every completed block). The score stride, the pooled rows
// and the production grid rule are the ALLOCATION max_blocks = max_cells / idx_block + 2 (Verifier::size_window); the
// kernel's live loop bound is each row's kStepNBid (the live context C). QSA_BENCH_MAX_CELLS sets max_cells (default C).
//
// It launches block_scores_seg_kernel DIRECTLY (not via qsa_block_scores_seg) so grid.x can be swept
// independently of the production sizing rule: dim3(gridx, ceil(nq/MQS)). The grid-stride loop is already
// grid-size-agnostic (wstride = gridDim.x * SCORE_WARPS), so the same work is redistributed across more/fewer warps -
// the output is identical, only parallelism (and thus latency hiding) changes. launch_pdl outside a PdlScope is a
// plain <<<>>> launch, and the kernel's pdl_wait()/pdl_launch_dependents() are no-ops (return at once) in a plain
// launch, so this measures the kernel's own cost at grid.x without the production launch wrapper.
//
// The kernel is the 128-wide-indexer base variant (A3B idx_dim == 128; the wide variant routes only at idx_dim 256):
// grid dim3(gridx, ceil(nq/16)), block 256, 32 KB of shared memory for the queries, each warp reading pooled[b] as a
// float4 per lane.
//
//   qsa_scorer_bench [C] [nq] [nslots] [iters] [gridx]
//     C       LIVE context in cells (default 32768); the rows score C / idx_block completed blocks
//     nq      query rows in the window (default 16, the live 2-slot x 8 verify window)
//     nslots  distinct slots, i.e. batch width (default 2)
//     iters   timed launches (default 20)
//     gridx   grid.x (default 256); sweep it to measure the parallelism scaling
//   env QSA_BENCH_MAX_CELLS  slot CAPACITY in cells (default = C). The ALLOCATION max_blocks = max_cells / idx_block + 2
//     sets the score stride, the pooled rows and the production grid rule; it is independent of the live context C.
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "../../../../src/models/qwen4exp/kernels/qsa_select_seg.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace k = basalt::kernels;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "cuda error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(2);                                                                                       \
        }                                                                                                        \
    } while (0)

int main(int argc, char** argv) {
    using namespace basalt::kernels;  // block_scores_seg_kernel, MQS, SCORE_WARPS, launch_pdl (anonymous-namespace members)
    const int64_t C = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int nq = argc > 2 ? std::atoi(argv[2]) : 16;
    const int nslots = argc > 3 ? std::atoi(argv[3]) : 2;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 20;
    const int gridx = argc > 5 ? std::atoi(argv[5]) : 256;
    if (C <= 0 || nq <= 0 || nslots <= 0 || iters <= 0 || gridx <= 0) {
        std::fprintf(stderr, "qsa_scorer_bench: C, nq, nslots, iters, gridx must be positive\n");
        return 2;
    }

    const k::QsaShapes S = k::qsa_real_shapes();
    const int idx_dim = (int) S.idx_dim;     // 128 for A3B
    const int idx_block = (int) S.idx_block;  // 4
    if (idx_dim != 128) {
        std::fprintf(stderr, "qsa_scorer_bench: this bench is for the 128-wide indexer (the base kernel); got %d\n", idx_dim);
        return 2;
    }
    // Allocation vs live (issue #3152 point 2): production sizes the score buffer, the pooled indexer and the grid rule
    // from the SLOT CAPACITY max_cells (Verifier::size_window: max_blocks = max_cells / idx_block + 2), while the kernel's
    // live loop bound is each row's kStepNBid (the live context). The stock bench tied the two together (max_blocks =
    // C / idx_block), so it reported a grid rule off the live length instead of the allocation. QSA_BENCH_MAX_CELLS sets
    // the capacity independently (default = C: allocation == live capacity, the old behaviour plus the production +2).
    int64_t max_cells = C;
    if (const char* env_mc = std::getenv("QSA_BENCH_MAX_CELLS")) max_cells = std::atoll(env_mc);
    if (max_cells < C) {
        std::fprintf(stderr, "qsa_scorer_bench: QSA_BENCH_MAX_CELLS (%lld) must be >= the live context C (%lld)\n",
                     (long long) max_cells, (long long) C);
        return 2;
    }
    const int64_t max_blocks = max_cells / idx_block + 2;  // ALLOCATION: score stride + pooled rows + grid-rule input
    const int64_t live_blocks = C / idx_block;             // LIVE blocks the rows score (0 .. live_blocks - 1)

    // one pooled-key array and one spare (dead) key per slot; the kernel reads pooled[b] for b < n_bid and dead at b == n_bid
    std::vector<float*> pooled(nslots), dead(nslots);
    const size_t pooled_bytes = (size_t) max_blocks * idx_dim * sizeof(float);  // pooled rows = max_cells / idx_block + 2
    for (int i = 0; i < nslots; ++i) {
        CK(cudaMalloc(&pooled[i], pooled_bytes));
        CK(cudaMemset(pooled[i], 0, pooled_bytes));
        CK(cudaMalloc(&dead[i], (size_t) idx_dim * sizeof(float)));
        CK(cudaMemset(dead[i], 0, (size_t) idx_dim * sizeof(float)));
    }

    float* q_idx = nullptr;
    float* scores = nullptr;
    int32_t* steps = nullptr;
    CK(cudaMalloc(&q_idx, (size_t) nq * 4 * idx_dim * sizeof(float)));   // IDX_HEADS == 4
    CK(cudaMemset(q_idx, 0, (size_t) nq * 4 * idx_dim * sizeof(float)));
    CK(cudaMalloc(&scores, (size_t) nq * max_blocks * sizeof(float)));
    CK(cudaMemset(scores, 0, (size_t) nq * max_blocks * sizeof(float)));   // deterministic pad beyond the live blocks
    CK(cudaMalloc(&steps, (size_t) nq * k::kStepCount * sizeof(int32_t)));

    // steps: pos = 0, n_kv = C (the LIVE context), n_bid = live_blocks - 1 (the live completed-block index; the kernel
    // scores 0 .. n_bid). The allocation max_blocks sets only the score stride / pooled rows / grid-rule input, NOT the
    // live loop bound - that is kStepNBid (issue #3152 point 2). width = 0; skip_identity is false, as in production.
    std::vector<int32_t> hsteps((size_t) nq * k::kStepCount);
    for (int q = 0; q < nq; ++q) {
        hsteps[(size_t) q * k::kStepCount + k::kStepPos] = 0;
        hsteps[(size_t) q * k::kStepCount + k::kStepNKv] = (int32_t) C;
        hsteps[(size_t) q * k::kStepCount + k::kStepNBid] = (int32_t)(live_blocks - 1);
        hsteps[(size_t) q * k::kStepCount + k::kStepWidth] = 0;
    }
    CK(cudaMemcpy(steps, hsteps.data(), hsteps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // the segment table: rows split into nslots contiguous segments, each row carrying its slot (the only field the
    // scorer reads from `rows`). segs is unused by this kernel but filled for a well-formed table.
    std::vector<k::QsaSeg> hrows(nq), hsegs(nslots);
    const int per = (nq + nslots - 1) / nslots;
    for (int q = 0; q < nq; ++q) {
        int slot = q / per;
        if (slot >= nslots) slot = nslots - 1;
        hrows[q] = k::QsaSeg{slot, q, 1, 0};
    }
    for (int i = 0; i < nslots; ++i) {
        const int first = i * per;
        int len = nq - first;
        if (len > per) len = per;
        if (len < 0) len = 0;
        hsegs[i] = k::QsaSeg{i, first, len, 0};
    }
    k::QsaSeg* d_rows = nullptr;
    k::QsaSeg* d_segs = nullptr;
    CK(cudaMalloc(&d_rows, (size_t) nq * sizeof(k::QsaSeg)));
    CK(cudaMalloc(&d_segs, (size_t) nslots * sizeof(k::QsaSeg)));
    CK(cudaMemcpy(d_rows, hrows.data(), hrows.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_segs, hsegs.data(), hsegs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice));

    std::vector<k::QsaSegSlot> hslots(nslots);
    for (int i = 0; i < nslots; ++i) {
        k::QsaSegSlot& s = hslots[i];
        s = k::QsaSegSlot{};
        s.pooled = pooled[i];
        s.dead = dead[i];
        s.pooled_stride = idx_dim;
        s.max_cells = (int32_t) max_cells;   // the slot CAPACITY (this kernel does not read it; set faithfully)
    }
    k::QsaSegSlot* d_slots = nullptr;
    CK(cudaMalloc(&d_slots, (size_t) nslots * sizeof(k::QsaSegSlot)));
    CK(cudaMemcpy(d_slots, hslots.data(), hslots.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice));

    k::QsaSegTable t;
    t.slots = d_slots;
    t.rows = d_rows;
    t.segs = d_segs;
    t.n_rows = nq;
    t.n_seg = nslots;

    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // launch geometry: production is dim3(256, ceil(nq/MQS)); sweep grid.x. grid.y splits the nq rows into MQS-row
    // tiles (one per CTA row); grid.x is the block-count knob the grid-stride loop divides the work across.
    const unsigned gy = (unsigned)((nq + MQS - 1) / MQS);
    const dim3 g((unsigned) gridx, gy);
    const dim3 blk(SCORE_WARPS * 32);
    const int skip = 0;  // matches the bench's prior default (qsa_block_scores_seg's skip_identity default)

    // warmup, then the timed loop (ncu profiles a few steady-state launches behind --launch-skip/--launch-count)
    launch_pdl(block_scores_seg_kernel, g, blk, 0, cs, t, q_idx, steps, (int) nq, max_blocks, scores, skip);
    CK(cudaStreamSynchronize(cs));
    CK(cudaEventRecord(e0, cs));
    for (int it = 0; it < iters; ++it)
        launch_pdl(block_scores_seg_kernel, g, blk, 0, cs, t, q_idx, steps, (int) nq, max_blocks, scores, skip);
    CK(cudaEventRecord(e1, cs));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));

    const double us = 1e3 * ms / iters;
    const double logical_bytes = (double) nq * live_blocks * idx_dim * 4.0;  // every row reads every LIVE block's key
    const double gbs = logical_bytes / (us * 1e-6) / 1e9;
    const int64_t wstride = (int64_t) gridx * SCORE_WARPS;
    const double blocks_per_warp = (double) live_blocks / (double) wstride;
    std::printf("qsa_scorer_bench: C=%lld max_cells=%lld max_blocks=%lld live_blocks=%lld nq=%d nslots=%d iters=%d "
                "gridx=%d\n",
                (long long) C, (long long) max_cells, (long long) max_blocks, (long long) live_blocks, nq, nslots,
                iters, gridx);
    std::printf("  block_scores_seg_kernel: %8.2f us/iter | logical selection read %7.1f GB/s | grid=(%d,%u) "
                "wstride=%lld ~%.1f blocks/warp\n",
                us, gbs, gridx, gy, (long long) wstride, blocks_per_warp);
    std::printf("  (logical = nq*live_blocks*idx_dim*4; max_blocks is the allocation stride; actual DRAM is lower via L2 reuse across a slot's rows - ncu reports it)\n");
    return 0;
}