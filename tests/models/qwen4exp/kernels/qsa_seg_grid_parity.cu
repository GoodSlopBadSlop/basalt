// tests/models/qwen4exp/kernels/qsa_seg_grid_parity.cu - the grid.x sizing rule of qsa_block_scores_seg is
// output-neutral and the scorer it drives is correct. block_scores_seg_kernel computes every (query, block) score in
// exactly one warp with fixed-order arithmetic (a float4 key row, a per-indexer-head dot reduced by an xor butterfly,
// relu, summed over heads), so gridDim.x only decides which warp strides which block - never a score. This test:
//   (1) launches the production kernel DIRECTLY at a spread of grid.x - below the SM floor, at it, at max_blocks/16,
//       at the cap and beyond - over random inputs at the real A3B indexer geometry, and requires the scores bitwise
//       identical (the rule may move grid.x; it may not move a bit);
//   (2) compares those scores against a plain double-precision CPU reference (max abs and rel error);
//   (3) checks one query's scores do not depend on the window width or the query's position in it;
//   (4) checks the production entry point qsa_block_scores_seg (which now sizes grid.x from the card) returns the
//       same bits the old fixed grid.x = 256 produced.
// It is a parity test, registered with basalt_gpu_test.
//   qsa_seg_grid_parity
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "../../../../src/models/qwen4exp/kernels/qsa_select_seg.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x, ...)                                                                                                  \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "cuda error %s at %s:%d %s\n",                                                     \
                         cudaGetErrorString(e_), __FILE__, __LINE__, "" __VA_ARGS__);                               \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

namespace k = basalt::kernels;

namespace {
int g_fail = 0;

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T)));
    CK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
// bitwise difference count of two float spans
size_t ndiff(const float* a, const float* b, size_t n) {
    const std::vector<float> x = down(a, n), y = down(b, n);
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(&x[i], &y[i], sizeof(float)) != 0;
    return c;
}
}  // namespace

int main() {
    using namespace basalt::kernels;  // block_scores_seg_kernel, MQS, SCORE_WARPS, IDX_DIM, IDX_HEADS, R, launch_pdl, Qsa*
    const k::QsaShapes S = k::qsa_real_shapes();
    const int D = (int) S.idx_dim;      // 128
    const int BLK = (int) S.idx_block;  // 4
    if (D != IDX_DIM || BLK != R) {
        std::fprintf(stderr, "qsa_seg_grid_parity: this test is for the %d-wide indexer; shapes say %d/%d\n", IDX_DIM, D,
                     BLK);
        return 2;
    }
    const int H = IDX_HEADS;  // 4 indexer heads the scorer reduces
    const int NSLOT = 2;
    std::mt19937 rng(0x9E3779B9u);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs), "stream");

    // ---- one window of random inputs at a given (nq, max_blocks); no_tail picks n_kv % BLK == 0 (no +1e9 tail row)
    struct In {
        int nq = 0, max_blocks = 0;
        float* pooled[2] = {nullptr, nullptr};
        float* dead[2] = {nullptr, nullptr};
        float* q_idx = nullptr;
        int32_t* steps = nullptr;
        QsaSeg* rows = nullptr;
        QsaSeg* segs = nullptr;
        QsaSegSlot* slots = nullptr;
        QsaSegTable table;
        std::vector<float> h_qidx;              // [nq*H*D]
        std::vector<int32_t> h_steps;           // [nq*kStepCount]
        std::vector<float> h_pooled[2];         // [max_blocks*D] each
        std::vector<float> h_dead[2];           // [D] each
        std::vector<int> slot_of;               // [nq]
        std::vector<int> nbid;                  // [nq]
        std::vector<int> nkv;                   // [nq]
    };
    auto build = [&](int nq, int max_blocks, bool no_tail) {
        In in;
        in.nq = nq;
        in.max_blocks = max_blocks;
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int s = 0; s < NSLOT; ++s) {
            in.h_pooled[s].resize((size_t) max_blocks * D);
            for (auto& v : in.h_pooled[s]) v = nd(rng);
            in.h_dead[s].resize(D);
            for (auto& v : in.h_dead[s]) v = nd(rng);
            in.pooled[s] = dalloc<float>((size_t) max_blocks * D);
            in.dead[s] = dalloc<float>(D);
            up(in.pooled[s], in.h_pooled[s]);
            up(in.dead[s], in.h_dead[s]);
        }
        in.h_qidx.resize((size_t) nq * H * D);
        for (auto& v : in.h_qidx) v = nd(rng);
        in.q_idx = dalloc<float>((size_t) nq * H * D);
        up(in.q_idx, in.h_qidx);
        in.h_steps.assign((size_t) nq * kStepCount, 0);
        in.slot_of.assign(nq, 0);
        in.nbid.assign(nq, 0);
        in.nkv.assign(nq, 0);
        for (int q = 0; q < nq; ++q) {
            const int slot = q % NSLOT;
            // query 0 (and, when asked, the query under test) scores every completed block; the rest vary, so the
            // window's `top` and the +1e9 tail rows are exercised, not just the all-complete path
            int nb = q == 0 ? max_blocks - 1 : (int) (rng() % (unsigned) max_blocks);
            const int nk = nb * BLK + (no_tail ? 0 : (q & 1));  // no_tail: n_kv a whole number of blocks
            in.h_steps[(size_t) q * kStepCount + kStepPos] = 0;
            in.h_steps[(size_t) q * kStepCount + kStepNKv] = nk;
            in.h_steps[(size_t) q * kStepCount + kStepNBid] = nb;
            in.h_steps[(size_t) q * kStepCount + kStepWidth] = nk;
            in.slot_of[q] = slot;
            in.nbid[q] = nb;
            in.nkv[q] = nk;
        }
        in.steps = dalloc<int32_t>((size_t) nq * kStepCount);
        up(in.steps, in.h_steps);
        std::vector<QsaSeg> hrows(nq), hsegs(NSLOT);
        for (int q = 0; q < nq; ++q) hrows[q] = QsaSeg{in.slot_of[q], q, 1, 0};
        const int per = (nq + NSLOT - 1) / NSLOT;
        for (int i = 0; i < NSLOT; ++i) {
            const int first = i * per;
            int len = nq - first;
            if (len > per) len = per;
            if (len < 0) len = 0;
            hsegs[i] = QsaSeg{i, first, len, 0};
        }
        in.rows = dalloc<QsaSeg>(nq);
        in.segs = dalloc<QsaSeg>(NSLOT);
        up(in.rows, hrows);
        up(in.segs, hsegs);
        std::vector<QsaSegSlot> hslots(NSLOT);
        for (int i = 0; i < NSLOT; ++i) {
            hslots[i] = QsaSegSlot{};
            hslots[i].pooled = in.pooled[i];
            hslots[i].dead = in.dead[i];
            hslots[i].pooled_stride = D;
            hslots[i].max_cells = max_blocks * BLK;
        }
        in.slots = dalloc<QsaSegSlot>(NSLOT);
        up(in.slots, hslots);
        in.table.slots = in.slots;
        in.table.rows = in.rows;
        in.table.segs = in.segs;
        in.table.n_rows = nq;
        in.table.n_seg = NSLOT;
        return in;
    };
    auto free_in = [&](In& in) {
        for (int s = 0; s < NSLOT; ++s) {
            cudaFree(in.pooled[s]);
            cudaFree(in.dead[s]);
        }
        cudaFree(in.q_idx);
        cudaFree(in.steps);
        cudaFree(in.rows);
        cudaFree(in.segs);
        cudaFree(in.slots);
    };
    // zero `scores`, launch the production kernel at grid.x = gx, sync
    auto run = [&](const In& in, int gx, float* scores) {
        CK(cudaMemset(scores, 0, (size_t) in.nq * in.max_blocks * sizeof(float)), "memset scores");
        const unsigned gy = (unsigned) ((in.nq + MQS - 1) / MQS);
        launch_pdl(block_scores_seg_kernel, dim3((unsigned) gx, gy), dim3(SCORE_WARPS * 32), 0, cs, in.table, in.q_idx,
                   in.steps, in.nq, in.max_blocks, scores, /*skip_identity=*/0);
        CK(cudaGetLastError(), "launch");
        CK(cudaStreamSynchronize(cs), "sync");
    };

    // ---- (1) grid.x invariance: the same window at a spread of grid.x is bitwise identical
    struct Cfg { int nq, mb; bool no_tail; const std::vector<int>* gxs; };
    const std::vector<int> gx_small{1, 3, 8, 64, 128, 256, 512, 1024};
    const std::vector<int> gx_mid{64, 123, 128, 256, 512, 2048, 4096};
    const std::vector<int> gx_tiny{1, 2, 16, 64, 256};
    const std::vector<Cfg> cfgs = {
        {16, 256, false, &gx_small},   // a full 16-row window, tail rows exercised, grid.x 1..1024
        {17, 2048, false, &gx_mid},    // two CTA rows (grid.y = 2) at the 8K-cell optimum's block count
        {1, 64, false, &gx_tiny},      // a single query, few blocks
        {8, 512, true, &gx_mid},       // no tail rows, grid.x 64..4096
    };
    for (const Cfg& c : cfgs) {
        const In in = build(c.nq, c.mb, c.no_tail);
        float* ref = dalloc<float>((size_t) c.nq * c.mb);
        run(in, 256, ref);
        const std::vector<float> href = down(ref, (size_t) c.nq * c.mb);
        // the reference must be non-vacuous: query 0 scores every block, so not all zeros
        size_t nonzero = 0;
        for (size_t i = 0; i < href.size(); ++i) nonzero += href[i] != 0.0f;
        if (nonzero == 0) {
            std::printf("grid.x invariance (nq %d, mb %d): FAIL - reference all zero (vacuous)\n", c.nq, c.mb);
            ++g_fail;
        }
        size_t worst = 0;
        for (int gx : *c.gxs) {
            if (gx == 256) continue;
            float* got = dalloc<float>((size_t) c.nq * c.mb);
            run(in, gx, got);
            worst = std::max(worst, ndiff(got, ref, (size_t) c.nq * c.mb));
            cudaFree(got);
        }
        cudaFree(ref);
        free_in(const_cast<In&>(in));
        if (worst) {
            std::printf("grid.x invariance (nq %d, mb %d): FAIL - %zu bits differ from grid.x = 256\n", c.nq, c.mb,
                        worst);
            ++g_fail;
        } else {
            std::printf("grid.x invariance (nq %2d, mb %5d): bitwise across grid.x {%s}, %zu/%zu scores non-zero\n",
                        c.nq, c.mb, [&] {
                            std::string s;
                            for (int g : *c.gxs) { if (g != 256) { if (!s.empty()) s += ","; s += std::to_string(g); } }
                            return s;
                        }()
                            .c_str(),
                        nonzero, href.size());
        }
    }

    // ---- (2) CPU reference: the kernel's scores match a double-precision sum (max abs and rel error)
    {
        const int nq = 16, mb = 2048;
        const In in = build(nq, mb, /*no_tail=*/true);
        float* got = dalloc<float>((size_t) nq * mb);
        run(in, 256, got);
        const std::vector<float> hg = down(got, (size_t) nq * mb);
        double max_abs = 0, max_rel = 0;
        size_t bad = 0;
        for (int q = 0; q < nq; ++q) {
            const int slot = in.slot_of[q], nb = in.nbid[q];
            const float* qrow = in.h_qidx.data() + (size_t) q * H * D;
            for (int b = 0; b <= nb && b < mb; ++b) {
                const float* key = (b == nb) ? in.h_dead[slot].data() : in.h_pooled[slot].data() + (size_t) b * D;
                double ref = 0;
                for (int h = 0; h < H; ++h) {
                    double d = 0;
                    for (int i = 0; i < D; ++i) d += (double) qrow[(size_t) h * D + i] * (double) key[i];
                    ref += d > 0 ? d : 0;
                }
                const double g = hg[(size_t) q * mb + b];
                const double ae = std::fabs(g - ref);
                const double re = ae / std::max(1.0, std::fabs(ref));
                max_abs = std::max(max_abs, ae);
                max_rel = std::max(max_rel, re);
                if (!(ae <= 1e-3 + 1e-3 * std::fabs(ref))) ++bad;  // allclose-style: atol + rtol*|ref|
            }
        }
        cudaFree(got);
        free_in(const_cast<In&>(in));
        if (bad) {
            std::printf("CPU reference: FAIL - %zu scores outside atol 1e-3 + rtol 1e-3 (max abs %.3e, max rel %.3e)\n",
                        bad, max_abs, max_rel);
            ++g_fail;
        } else {
            std::printf("CPU reference (nq %d, mb %d, no tail): max abs %.3e, max rel %.3e over %d written scores\n",
                        nq, mb, max_abs, max_rel, nq * (mb - 1));
        }
    }

    // ---- (3) window / position independence: one query's scores do not depend on the window width or its position
    {
        const int mb = 512;
        const int D_ = D;
        // the query under test: fixed data, slot 0, n_bid = mb/2 (so neighbours can raise `top` without touching it)
        std::vector<float> qdata((size_t) H * D_);
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto& v : qdata) v = nd(rng);
        }
        const int q_nb = mb / 2, q_nk = q_nb * BLK;
        // The key pools (both slots) are FIXED and identical across every window: the query under test reads slot 0,
        // so its scores may only differ if the window composition does - not if the keys change. Only q_idx, steps and
        // rows vary per case below.
        std::vector<float> hpooled[2], hdead[2];
        {
            std::normal_distribution<float> nd0(0.f, 1.f);
            for (int s = 0; s < NSLOT; ++s) {
                hpooled[s].resize((size_t) mb * D_);
                for (auto& v : hpooled[s]) v = nd0(rng);
                hdead[s].resize(D_);
                for (auto& v : hdead[s]) v = nd0(rng);
            }
        }
        auto extract = [&](const In& in, int pos, float* scores) {
            return down(scores + (size_t) pos * mb, (size_t) mb);
        };
        std::vector<float> base;
        struct Case { int nq, pos; };
        const std::vector<Case> cases = {{1, 0}, {16, 5}, {16, 15}, {17, 16}, {32, 20}};
        // build each window: the query under test at `pos` with its fixed data/slot/steps; every other row random
        for (const Case& c : cases) {
            In in;
            in.nq = c.nq;
            in.max_blocks = mb;
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int s = 0; s < NSLOT; ++s) {
                in.h_pooled[s] = hpooled[s];  // the fixed pool: identical keys in every window
                in.h_dead[s] = hdead[s];
                in.pooled[s] = dalloc<float>((size_t) mb * D_);
                in.dead[s] = dalloc<float>(D_);
                up(in.pooled[s], in.h_pooled[s]);
                up(in.dead[s], in.h_dead[s]);
            }
            in.h_qidx.resize((size_t) c.nq * H * D_);
            for (auto& v : in.h_qidx) v = nd(rng);
            // overwrite the query under test's row with its fixed data, slot 0
            std::memcpy(in.h_qidx.data() + (size_t) c.pos * H * D_, qdata.data(), (size_t) H * D_ * sizeof(float));
            in.q_idx = dalloc<float>((size_t) c.nq * H * D_);
            up(in.q_idx, in.h_qidx);
            in.h_steps.assign((size_t) c.nq * kStepCount, 0);
            in.slot_of.assign(c.nq, 0);
            in.nbid.assign(c.nq, 0);
            in.nkv.assign(c.nq, 0);
            for (int q = 0; q < c.nq; ++q) {
                int slot, nb, nk;
                if (q == c.pos) {
                    slot = 0;
                    nb = q_nb;
                    nk = q_nk;
                } else {
                    slot = (int) (rng() % NSLOT);
                    nb = (int) (rng() % (unsigned) mb);  // some above, some below the query under test's n_bid
                    nk = nb * BLK + (int) (rng() % BLK);
                }
                in.h_steps[(size_t) q * kStepCount + kStepPos] = 0;
                in.h_steps[(size_t) q * kStepCount + kStepNKv] = nk;
                in.h_steps[(size_t) q * kStepCount + kStepNBid] = nb;
                in.h_steps[(size_t) q * kStepCount + kStepWidth] = nk;
                in.slot_of[q] = slot;
                in.nbid[q] = nb;
                in.nkv[q] = nk;
            }
            in.steps = dalloc<int32_t>((size_t) c.nq * kStepCount);
            up(in.steps, in.h_steps);
            // the query under test must read slot 0's pools: force its row's slot to 0
            std::vector<QsaSeg> hrows(c.nq), hsegs(NSLOT);
            for (int q = 0; q < c.nq; ++q) hrows[q] = QsaSeg{in.slot_of[q], q, 1, 0};
            const int per = (c.nq + NSLOT - 1) / NSLOT;
            for (int i = 0; i < NSLOT; ++i) {
                const int first = i * per;
                int len = c.nq - first;
                if (len > per) len = per;
                if (len < 0) len = 0;
                hsegs[i] = QsaSeg{i, first, len, 0};
            }
            in.rows = dalloc<QsaSeg>(c.nq);
            in.segs = dalloc<QsaSeg>(NSLOT);
            up(in.rows, hrows);
            up(in.segs, hsegs);
            std::vector<QsaSegSlot> hslots(NSLOT);
            for (int i = 0; i < NSLOT; ++i) {
                hslots[i] = QsaSegSlot{};
                hslots[i].pooled = in.pooled[i];
                hslots[i].dead = in.dead[i];
                hslots[i].pooled_stride = D_;
                hslots[i].max_cells = mb * BLK;
            }
            in.slots = dalloc<QsaSegSlot>(NSLOT);
            up(in.slots, hslots);
            in.table.slots = in.slots;
            in.table.rows = in.rows;
            in.table.segs = in.segs;
            in.table.n_rows = c.nq;
            in.table.n_seg = NSLOT;
            float* scores = dalloc<float>((size_t) c.nq * mb);
            run(in, 256, scores);
            const std::vector<float> row = extract(in, c.pos, scores);
            if (base.empty())
                base = row;
            else {
                size_t d = 0;
                for (int i = 0; i < mb; ++i) d += std::memcmp(&row[i], &base[i], sizeof(float)) != 0;
                if (d) {
                    std::printf("window/position independence: FAIL - query at nq %d pos %d differs in %zu/%d scores\n",
                                c.nq, c.pos, d, mb);
                    ++g_fail;
                }
            }
            cudaFree(scores);
            free_in(in);
        }
        if (g_fail == 0)
            std::printf("window/position independence: one query's %d scores bitwise identical across nq {1,16,17,32} "
                        "and positions {0,5,15,16,20}\n",
                        mb);
    }

    // ---- (4) the production entry point returns the old fixed grid.x = 256's bits (the rule moved grid.x, not a score)
    {
        const int nq = 16, mb = 2048;
        const In in = build(nq, mb, /*no_tail=*/false);
        float* api = dalloc<float>((size_t) nq * mb);
        k::qsa_block_scores_seg(in.table, in.q_idx, in.steps, nq, mb, S, api, cs, /*skip_identity=*/false);
        CK(cudaStreamSynchronize(cs), "sync api");
        float* fixed = dalloc<float>((size_t) nq * mb);
        run(in, 256, fixed);
        const size_t d = ndiff(api, fixed, (size_t) nq * mb);
        cudaFree(api);
        cudaFree(fixed);
        free_in(const_cast<In&>(in));
        if (d) {
            std::printf("entry point qsa_block_scores_seg: FAIL - %zu bits differ from grid.x = 256\n", d);
            ++g_fail;
        } else {
            std::printf("entry point qsa_block_scores_seg (nq %d, mb %d): bitwise equal to grid.x = 256 under the SM-sized "
                        "grid.x rule\n",
                        nq, mb);
        }
    }

    std::printf("%s\n", g_fail ? "qsa_seg_grid_parity: FAIL" : "qsa_seg_grid_parity: OK (bitwise)");
    return g_fail ? 1 : 0;
}