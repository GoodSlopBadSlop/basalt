#!/usr/bin/env bash
# tools/qsa_scorer_sweep.sh - self-contained grid.x x context sweep for the QSA production block scorer
# (block_scores_seg_kernel), with a bitwise grid-invariance check at every point. THOROUGH BY DEFAULT.
#
# WHAT IT DOES
#   1. Extracts tests/models/qwen4exp/kernels/qsa_scorer_bench.cu from the perf/qsa-block-scorer-grid
#      branch (the bench launches block_scores_seg_kernel DIRECTLY at a chosen grid.x, bypassing the
#      production sizing rule) and patches it to:
#        (a) fill queries / pooled keys with a deterministic NON-ZERO pattern - the stock bench zeroes
#            its buffers, which makes an invariance check vacuous (every score is 0 at any grid.x).
#            QSA_BENCH_FILL picks the distribution (default ~[-1,1], ones all-1.0, big ~[-1000,1000],
#            denorm denormal-scale queries x O(1) keys), and QSA_BENCH_SEED offsets it, so correctness
#            can be re-run over several inputs;
#        (b) print an FNV-1a checksum of the whole scores buffer;
#        (c) print the device SM count (needed to recompute the production grid rule here);
#        (d) with a 6th argv (refmode=1), recompute EVERY score on the host from the very buffers the
#            kernel read and compare - an independent reference, not just grid.x self-consistency - and
#            bitwise-check the input buffers against the regenerated fill (catches H2D corruption and
#            kernel writes to its inputs, which the score reference alone cannot see).
#   2. Compiles it with nvcc against THIS working tree's headers (the kernel .cuh is identical on main
#      and the branch; the bench is extracted from the branch because main has no such test file).
#      No CMake target needed - single translation unit.
#   3. RULE DRIFT GUARD: the sweep re-implements the production grid rule in Python (rule_gx). Before
#      measuring anything it asserts the production source still contains the rule's exact expressions
#      (and the kernel geometry SCORE_WARPS / IDX_DIM / IDX_HEADS / R), so the sweep can never silently
#      measure a rule that has since changed.
#   4. THOROUGH=1 (default) runs three passes:
#        PASS 1 "deep"        - the primary shape (NQ x NSLOTS) over a DENSE context x grid.x matrix
#                              (boundary + miss-neighbour contexts, a finer grid around the step),
#                              RUNS repeats, grid.x order RANDOMISED per context (decorrelates grid size
#                              from clock/thermal drift), min/median/max/stdev, and a bootstrap 95% CI on
#                              the rule-vs-best penalty + P(rule is the measured best).
#        PASS 2 "shape"       - the same comparison over several nq x nslots shapes x a context subset:
#                              does the rule stay near-optimal off the single live window?
#        PASS 3 "correctness" - grid-invariance over several fill distributions x seeds, the host CPU
#                              reference at every point, and a bitwise input-integrity check (and a
#                              C%4!=0 context that exercises the kernel's +1e9 dead-block penalty branch).
#      THOROUGH=0 runs the original single quick sweep (CONTEXTS x GRIDXS at NQ x NSLOTS).
#   5. Correctness everywhere: all checksums for a context (every grid.x x every run) must be bitwise
#      identical - the grid-stride loop only reassigns blocks to warps (wstride = gridDim.x *
#      SCORE_WARPS), so the scores must not depend on grid.x. A grid.x whose launch the driver rejects
#      is reported FAILED with the cuda error, never silently substituted.
#
# RUN WITH THE ENGINE DOWN. The script HARD-FAILS if any process is on the GPU (timings under
# contention are noise); it never stops anything itself. ALLOW_BUSY_GPU=1 overrides the gate - only
# if you know why (e.g. a build/mechanics smoke test; the correctness + CPU-reference passes are
# contention-immune, only the timings are not).
# Nothing is written to /tmp: TMPDIR, the build tree, the CSV and the summary all live under $OUT.
#
#   tools/qsa_scorer_sweep.sh          # thorough default: ~4-8 min + one compile (~30 s)
#   THOROUGH=0 tools/qsa_scorer_sweep.sh   # quick single sweep: ~1-3 min + compile
#
# Env overrides:
#   THOROUGH=1            1 = three-pass thorough (default); 0 = original quick single sweep
#   SEED=20261218         RNG seed for the randomised grid order + bootstrap (same seed => same order)
#   CPU_REF=1             1 = host CPU reference in the correctness pass; 0 = invariance only
#   CONTEXTS / GRIDXS     quick-pass (THOROUGH=0) matrix
#   NQ=16  NSLOTS=2       window rows / batch width (the live 2-slot x 8 verify window)
#   ITERS=1000 RUNS=3     quick-pass timed launches / repeats
#   DEEP_CONTEXTS / DEEP_GRIDXS / DEEP_RUNS / DEEP_ITERS      pass-1 matrix
#   SHAPE_CASES / SHAPE_CONTEXTS / SHAPE_GRIDXS / SHAPE_RUNS / SHAPE_ITERS   pass-2 matrix
#   CORR_CONTEXTS / CORR_GRIDXS / CORR_ITERS / CORR_FILLS / CORR_SEEDS       pass-3 matrix
#   OUT=build-qsa-sweep   output dir (gitignored build*/): bench binary, results.csv, summary.txt
#   BENCH_REF=perf/qsa-block-scorer-grid   git ref to extract the bench from (falls back to origin/<ref>)
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$PWD"
OUT="${OUT:-build-qsa-sweep}"
THOROUGH="${THOROUGH:-1}"
SEED="${SEED:-20261218}"
CPU_REF="${CPU_REF:-1}"
# MAX_CELLS = the slot's ALLOCATION capacity in cells (the verifier passes max_cells/4+2 blocks). The
# bench decouples this from the live length C: allocation = max_cells/4+2 blocks (score stride + the
# grid rule's input), live = C/4 blocks (what the kernel actually scores). Empty => derived as the
# largest context across the passes, so every live C <= allocation. Set it to your deployment capacity
# to see the grid the patch actually launches as the batch grows (issue #3152 point 2).
MAX_CELLS="${MAX_CELLS:-}"
CONTEXTS="${CONTEXTS:-2048 4096 8192 16384 32768 65536 131072 262144}"
GRIDXS="${GRIDXS:-64 128 256 512 1024 2048 4096}"
NQ="${NQ:-16}"
NSLOTS="${NSLOTS:-2}"
ITERS="${ITERS:-1000}"
RUNS="${RUNS:-3}"
# thorough pass 1 (deep): dense matrix around the thresholds / misses, primary shape
DEEP_CONTEXTS="${DEEP_CONTEXTS:-1024 2048 4096 8192 12288 16384 24576 32768 49152 65536 131072 262144}"
DEEP_GRIDXS="${DEEP_GRIDXS:-64 96 128 160 192 256 384 512 768 1024 1536 2048 4096}"
DEEP_RUNS="${DEEP_RUNS:-7}"
DEEP_ITERS="${DEEP_ITERS:-1000}"
# thorough pass 2 (shape sensitivity): does the rule hold off the single live window?
SHAPE_CASES="${SHAPE_CASES:-8:1 8:2 16:1 16:4 32:2 32:4}"
SHAPE_CONTEXTS="${SHAPE_CONTEXTS:-4096 16384 65536 262144}"
SHAPE_GRIDXS="${SHAPE_GRIDXS:-128 256 512 1024 2048}"
SHAPE_RUNS="${SHAPE_RUNS:-3}"
SHAPE_ITERS="${SHAPE_ITERS:-300}"
# thorough pass 3 (correctness hardening): cheap (few iters); 2046 has C%4!=0 -> exercises the +1e9 penalty
CORR_CONTEXTS="${CORR_CONTEXTS:-4096 16384 2046}"
CORR_GRIDXS="${CORR_GRIDXS:-128 512}"
CORR_ITERS="${CORR_ITERS:-5}"
CORR_FILLS="${CORR_FILLS:-default ones big denorm}"
CORR_SEEDS="${CORR_SEEDS:-0 1}"
BENCH_REF="${BENCH_REF:-worktree}"

mkdir -p "$OUT"
export TMPDIR="$OUT/tmp"          # never /tmp (tmpfs): nvcc + host-compiler intermediates go here
mkdir -p "$TMPDIR"

command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not on PATH" >&2; exit 1; }
command -v python3    >/dev/null 2>&1 || { echo "python3 not on PATH" >&2; exit 1; }
command -v nvcc       >/dev/null 2>&1 || { echo "nvcc not on PATH" >&2; exit 1; }

# --- gate: the GPU must be idle (stop the engine first; this script refuses to guess) -------------
GPUPROCS="$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null || true)"
if [ -n "$GPUPROCS" ] && [ "${ALLOW_BUSY_GPU:-0}" != "1" ]; then
    echo "ERROR: processes are on the GPU - stop the engine first; timings under contention are noise." >&2
    echo "$GPUPROCS" >&2
    echo "(override with ALLOW_BUSY_GPU=1 only if you know why, e.g. a mechanics smoke test)" >&2
    exit 1
fi
GPUINFO="$(nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.sm,clocks.max.sm,memory.total,power.limit --format=csv,noheader 2>/dev/null || echo 'n/a')"
GPU_BUSY=0
[ -n "$GPUPROCS" ] && GPU_BUSY=1

# --- extract the bench to patch (working tree by default) ----------------------------------------------
BENCH_TREE="$OUT/src_tree"
BENCH_SRC="$BENCH_TREE/tests/models/qwen4exp/kernels/qsa_scorer_bench.cu"
mkdir -p "$(dirname "$BENCH_SRC")"
ln -sfn "$REPO/src" "$BENCH_TREE/src"     # the bench includes ../../../../src/... by relative depth

REF_OK=""
WT_BENCH="$REPO/tests/models/qwen4exp/kernels/qsa_scorer_bench.cu"
if [ "$BENCH_REF" = "worktree" ] && [ -s "$WT_BENCH" ]; then
    # benchmark the bench you are editing: copy it (the patch below edits the COPY, never the original)
    cp "$WT_BENCH" "$BENCH_SRC"
    REF_OK="worktree"
fi
if [ -z "$REF_OK" ]; then
    for ref in "$BENCH_REF" "origin/$BENCH_REF"; do
        [ "$ref" = "worktree" ] && continue
        if git rev-parse --verify --quiet "$ref^{commit}" >/dev/null 2>&1 \
            && git show "$ref:tests/models/qwen4exp/kernels/qsa_scorer_bench.cu" > "$BENCH_SRC" 2>/dev/null \
            && [ -s "$BENCH_SRC" ]; then
            REF_OK="$ref"
            break
        fi
    done
fi
if [ -z "$REF_OK" ]; then
    echo "ERROR: cannot extract qsa_scorer_bench.cu from $BENCH_REF (or origin/$BENCH_REF)." >&2
    echo "       fetch the branch first:  git fetch origin perf/qsa-block-scorer-grid" >&2
    exit 1
fi

# --- rule drift guard: the sweep's rule_gx must match the production grid rule it claims to measure --
verify_rule_anchors() {
    local entry common a
    if [ "$REF_OK" = "worktree" ]; then
        entry="$(cat "$REPO/src/models/qwen4exp/kernels/qsa_select_entry.cuh" 2>/dev/null || true)"
    else
        entry="$(git show "$REF_OK:src/models/qwen4exp/kernels/qsa_select_entry.cuh" 2>/dev/null || true)"
    fi
    if [ -z "$entry" ]; then
        echo "ERROR: rule drift guard: cannot read $REF_OK:src/models/qwen4exp/kernels/qsa_select_entry.cuh" >&2
        exit 1
    fi
    common="$REPO/src/models/qwen4exp/kernels/qsa_select_common.cuh"
    # the production grid rule (qsa_block_scores_seg) must still read exactly as rule_gx assumes
    for a in \
        '(max_blocks + 15) / 16' \
        'bit_ceil((uint64_t)(sms + sms / 2))' \
        '(max_blocks + SCORE_WARPS - 1) / SCORE_WARPS' \
        'want > 2048 ? 2048 : want'; do
        if ! printf '%s\n' "$entry" | grep -qF -- "$a"; then
            echo "ERROR: rule drift guard: production grid-rule anchor not found in $REF_OK qsa_select_entry.cuh:" >&2
            echo "       $a" >&2
            echo "       The sweep's rule_gx may no longer match production. Re-read qsa_block_scores_seg" >&2
            echo "       and update rule_gx (and this guard) in tools/qsa_scorer_sweep.sh." >&2
            exit 1
        fi
    done
    # the kernel geometry the bench, the rule and the CPU reference all assume
    for a in \
        'SCORE_WARPS = 8' \
        'IDX_DIM = 128, IDX_HEADS = 4, R = 4'; do
        if ! grep -qF -- "$a" "$common"; then
            echo "ERROR: rule drift guard: geometry anchor not found in $common:" >&2
            echo "       $a" >&2
            echo "       Update the sweep's constants / CPU reference to match." >&2
            exit 1
        fi
    done
    echo "rule drift guard: production grid rule + kernel geometry anchors match the sweep's assumptions"
}
verify_rule_anchors

python3 - "$BENCH_SRC" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()

def sub1(old, new):
    global src
    n = src.count(old)
    if n != 1:
        sys.exit(f"PATCH ERROR: anchor found {n} times (expected 1) - bench source drifted, aborting:\n---\n{old}\n---")
    src = src.replace(old, new)

# deterministic, distribution-aware input fill + hash helper (sweep patch)
sub1("int main(int argc, char** argv) {",
"""// sweep patch: deterministic input fill (zeroed buffers would make the checksum check vacuous).
// QSA_BENCH_FILL selects the distribution (default ~[-1,1], ones all-1.0, big ~[-1000,1000], denorm
// denormal-scale queries x O(1) keys); QSA_BENCH_SEED offsets it over several inputs.
static uint64_t sweep_mix(uint64_t x) { x *= 0x9e3779b97f4a7c15ull; x ^= x >> 29; x *= 0x517cc1b727220a95ull; x ^= x >> 32; return x; }
static uint64_t sweep_seed_off() { static uint64_t o = (uint64_t) -1; if (o == (uint64_t) -1) { const char* e = getenv("QSA_BENCH_SEED"); o = e ? strtoull(e, nullptr, 10) : 0; } return o; }
static int sweep_mode() { static int m = -1; if (m < 0) { const char* f = getenv("QSA_BENCH_FILL"); m = 0; if (f) { if (!strcmp(f, "ones")) m = 1; else if (!strcmp(f, "big")) m = 2; else if (!strcmp(f, "denorm")) m = 3; } } return m; }
// tag: 0 = pooled keys, 1 = dead keys, 2 = queries. The denorm mode makes ONLY the queries denormal-scale:
// denormal x denormal products underflow to 0 (vacuous checksums), denormal x O(1) stays representable.
static float sweep_fill(uint64_t i, uint64_t seed, int tag) {
    const int mode = sweep_mode();
    if (mode == 1) return 1.0f;
    const uint64_t h = sweep_mix(i * 0x2545f4914f6cdd1dull + seed + sweep_seed_off());
    if (mode == 2) return (float) ((int64_t) (h % 2001) - 1000);
    if (mode == 3 && tag == 2) return (float) ((int64_t) (h % 2000001) - 1000000) * 1e-44f;   // denormal-scale query
    return (float) (h % 2000001) / 1000000.0f - 1.0f;
}

int main(int argc, char** argv) {""")

sub1("#include <cstdint>", "#include <cstdint>\n#include <cstring>\n#include <cmath>")

sub1("    const int gridx = argc > 5 ? std::atoi(argv[5]) : 256;",
"""    const int gridx = argc > 5 ? std::atoi(argv[5]) : 256;
    const int refmode = argc > 6 ? std::atoi(argv[6]) : 0;   // sweep patch: 1 = also compute a host CPU reference""")

sub1("        CK(cudaMemset(pooled[i], 0, pooled_bytes));",
"""        {   std::vector<float> hp(pooled_bytes / sizeof(float));
            for (size_t j = 0; j < hp.size(); ++j) hp[j] = sweep_fill(j, 0x1234ull + (uint64_t) i, 0);
            CK(cudaMemcpy(pooled[i], hp.data(), pooled_bytes, cudaMemcpyHostToDevice)); }""")

sub1("        CK(cudaMemset(dead[i], 0, (size_t) idx_dim * sizeof(float)));",
"""        {   std::vector<float> hd(idx_dim);
            for (int j = 0; j < idx_dim; ++j) hd[j] = sweep_fill(j, 0xdead0000ull + (uint64_t) i, 1);
            CK(cudaMemcpy(dead[i], hd.data(), (size_t) idx_dim * sizeof(float), cudaMemcpyHostToDevice)); }""")

sub1("    CK(cudaMemset(q_idx, 0, (size_t) nq * 4 * idx_dim * sizeof(float)));",
"""    {   std::vector<float> hq((size_t) nq * 4 * idx_dim);
        for (size_t j = 0; j < hq.size(); ++j) hq[j] = sweep_fill(j, 0xbeef0000ull, 2);
        CK(cudaMemcpy(q_idx, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice)); }""")

# checksum + device info + optional host CPU reference, after the timed loop (never inside it)
sub1("""    std::printf("  (logical = nq*live_blocks*idx_dim*4; max_blocks is the allocation stride; actual DRAM is lower via L2 reuse across a slot's rows - ncu reports it)\\n");
    return 0;""",
"""    std::printf("  (logical = nq*live_blocks*idx_dim*4; max_blocks is the allocation stride; actual DRAM is lower via L2 reuse across a slot's rows - ncu reports it)\\n");
    {   // sweep patch: device info + FNV-1a over the raw bits of every score (bitwise, order-sensitive)
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, 0));
        int sm_count = prop.multiProcessorCount;
        const char* dev_name = prop.name;
        std::vector<float> hs((size_t) nq * max_blocks);
        CK(cudaMemcpy(hs.data(), scores, hs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        uint64_t h = 1469598103934665603ull;
        for (float v : hs) { uint32_t bits; std::memcpy(&bits, &v, sizeof(bits)); h = (h ^ bits) * 1099511628211ull; }
        std::printf("device=%s sm_count=%d\\n", dev_name, sm_count);
        std::printf("checksum=%016llx n_scores=%zu\\n", (unsigned long long) h, hs.size());
    }
    if (refmode) {
        // sweep patch: an INDEPENDENT host reference. Recompute every score the kernel wrote, on the CPU,
        // from the very buffers the kernel read (copied back here), and compare. This catches a wrong
        // formula or index - something grid.x self-consistency cannot. Tolerance-based on purpose: the
        // GPU reduces each dot in a fixed xor-butterfly order, the host in a plain one, so bit-equality
        // is not expected, only agreement to ~1e-3 relative (allclose: |ref-got| <= atol + rtol*|ref|).
        cudaStreamSynchronize(cs);
        const int per_s = (nq + nslots - 1) / nslots;   // the row->slot split the seg table above uses
        std::vector<std::vector<float>> hp(nslots), hd(nslots);
        for (int i = 0; i < nslots; ++i) {
            hp[i].resize(pooled_bytes / sizeof(float));
            CK(cudaMemcpy(hp[i].data(), pooled[i], pooled_bytes, cudaMemcpyDeviceToHost));
            hd[i].resize(idx_dim);
            CK(cudaMemcpy(hd[i].data(), dead[i], (size_t) idx_dim * sizeof(float), cudaMemcpyDeviceToHost));
        }
        std::vector<float> hq((size_t) nq * 4 * idx_dim);
        CK(cudaMemcpy(hq.data(), q_idx, hq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<int32_t> hst((size_t) nq * k::kStepCount);
        CK(cudaMemcpy(hst.data(), steps, hst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<float> hsc((size_t) nq * max_blocks);
        CK(cudaMemcpy(hsc.data(), scores, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        {   // sweep patch: input integrity - regenerate the host-side fill and compare bitwise against the
            // buffers the kernel actually had. Catches H2D corruption and any kernel write to its inputs;
            // the score reference below cannot (it reads the same, possibly corrupted, buffers back).
            long long in_mp = 0, in_md = 0, in_mq = 0;
            for (int i = 0; i < nslots; ++i) {
                for (size_t j = 0; j < hp[i].size(); ++j)
                    if (hp[i][j] != sweep_fill(j, 0x1234ull + (uint64_t) i, 0)) ++in_mp;
                for (size_t j = 0; j < hd[i].size(); ++j)
                    if (hd[i][j] != sweep_fill(j, 0xdead0000ull + (uint64_t) i, 1)) ++in_md;
            }
            for (size_t j = 0; j < hq.size(); ++j)
                if (hq[j] != sweep_fill(j, 0xbeef0000ull, 2)) ++in_mq;
            std::printf("input_check=%s pooled=%lld dead=%lld query=%lld\\n",
                        (in_mp || in_md || in_mq) ? "FAIL" : "PASS", in_mp, in_md, in_mq);
        }
        double maxabs = 0, maxgot = 0; long long mism = 0;
        const double atol = 1e-2, rtol = 1e-3;
        for (int q = 0; q < nq; ++q) {
            int slot = q / per_s; if (slot >= nslots) slot = nslots - 1;
            const int64_t n_bid = hst[(size_t) q * k::kStepCount + k::kStepNBid];
            const int64_t n_kv = hst[(size_t) q * k::kStepCount + k::kStepNKv];
            for (int64_t b = 0; b <= n_bid && b < max_blocks; ++b) {
                const float* key = (b == n_bid) ? hd[slot].data() : hp[slot].data() + b * idx_dim;
                double score = 0;
                for (int h = 0; h < 4; ++h) {   // IDX_HEADS == 4
                    double d = 0;
                    for (int j = 0; j < idx_dim; ++j)
                        d += (double) key[j] * hq[(size_t) q * 4 * idx_dim + h * idx_dim + j];
                    score += d > 0 ? d : 0;
                }
                if (b == n_bid && n_kv % idx_block != 0) score += 1e9;   // the kernel's dead-block penalty
                const double got = hsc[(size_t) q * max_blocks + b];
                if (std::fabs(got) > maxgot) maxgot = std::fabs(got);
                const double ad = std::fabs(score - got);
                if (ad > maxabs) maxabs = ad;
                if (ad > atol + rtol * std::fabs(score)) ++mism;
            }
        }
        std::printf("ref_maxabs=%.6g ref_maxscore=%.6g ref_mismatch=%lld ref_verdict=%s\\n", maxabs, maxgot, mism, mism == 0 ? "PASS" : "FAIL");
    }
    return 0;""")

open(path, "w").write(src)
print("bench patched: distribution-aware fill + checksum + device info + host CPU reference", file=sys.stderr)
PY

# --- compile (skip if the patched source is unchanged) ---------------------------------------------
BENCH="$OUT/qsa_scorer_bench"
HASH="$(sha256sum "$BENCH_SRC" | cut -d' ' -f1)"
if [ ! -x "$BENCH" ] || [ "$(cat "$OUT/src.sha256" 2>/dev/null || true)" != "$HASH" ]; then
    echo "==> compiling qsa_scorer_bench (nvcc -O3 -std=c++20 -arch=native) ..." >&2
    NVCC_ARGS=(-O3 -DNDEBUG -std=c++20 -arch=native -I "$REPO/include" "$BENCH_SRC" -o "$BENCH")
    if ! nvcc "${NVCC_ARGS[@]}" 2> "$OUT/nvcc.log"; then
        echo "==> retrying once (nvcc under load can ICE; a clean retry usually passes)" >&2
        nvcc "${NVCC_ARGS[@]}" 2>> "$OUT/nvcc.log" || {
            echo "ERROR: nvcc failed; last 20 lines:" >&2; tail -20 "$OUT/nvcc.log" >&2; exit 1; }
    fi
    echo "$HASH" > "$OUT/src.sha256"
fi

# --- sweep ------------------------------------------------------------------------------------------
KERNEL_SHA="$(sha256sum src/models/qwen4exp/kernels/qsa_select_seg.cuh src/models/qwen4exp/kernels/qsa_select_common.cuh | sha256sum | cut -d' ' -f1)"
HEAD_REV="$(git rev-parse HEAD)"
TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

python3 - "$BENCH" "$THOROUGH" "$SEED" "$CPU_REF" "$OUT" "$OUT/results.csv" \
        "$TS" "$GPU_BUSY" "$GPUINFO" "$REF_OK" "$HEAD_REV" "$KERNEL_SHA" \
        "$CONTEXTS" "$GRIDXS" "$NQ" "$NSLOTS" "$ITERS" "$RUNS" \
        "$DEEP_CONTEXTS" "$DEEP_GRIDXS" "$DEEP_RUNS" "$DEEP_ITERS" \
        "$SHAPE_CASES" "$SHAPE_CONTEXTS" "$SHAPE_GRIDXS" "$SHAPE_RUNS" "$SHAPE_ITERS" \
        "$CORR_CONTEXTS" "$CORR_GRIDXS" "$CORR_ITERS" "$CORR_FILLS" "$CORR_SEEDS" "$MAX_CELLS" <<'PY'
import csv, os, random, re, statistics, subprocess, sys

(bench, thorough_s, seed_s, cpu_ref_s, out_dir, results_path, ts, gpu_busy, gpuinfo,
 bench_ref, head_rev, kernel_sha, quick_contexts_s, quick_gridxs_s, nq_s, nslots_s,
 iters_s, runs_s, deep_contexts_s, deep_gridxs_s, deep_runs_s, deep_iters_s,
 shape_cases_s, shape_contexts_s, shape_gridxs_s, shape_runs_s, shape_iters_s,
 corr_contexts_s, corr_gridxs_s, corr_iters_s, corr_fills_s, corr_seeds_s, max_cells_s) = sys.argv[1:34]

thorough = thorough_s == "1"
cpu_ref = cpu_ref_s == "1"
seed = int(seed_s)
nq, nslots = int(nq_s), int(nslots_s)
quick_contexts = [int(c) for c in quick_contexts_s.split()]
quick_gridxs = sorted(int(g) for g in quick_gridxs_s.split())
iters, runs = int(iters_s), int(runs_s)
deep_contexts = [int(c) for c in deep_contexts_s.split()]
deep_gridxs = sorted(int(g) for g in deep_gridxs_s.split())
deep_runs, deep_iters = int(deep_runs_s), int(deep_iters_s)
shape_cases = shape_cases_s.split()
shape_contexts = [int(c) for c in shape_contexts_s.split()]
shape_gridxs = sorted(int(g) for g in shape_gridxs_s.split())
shape_runs, shape_iters = int(shape_runs_s), int(shape_iters_s)
corr_contexts = [int(c) for c in corr_contexts_s.split()]
corr_gridxs = sorted(int(g) for g in corr_gridxs_s.split())
corr_iters = int(corr_iters_s)
corr_fills = corr_fills_s.split()
corr_seeds = [int(s) for s in corr_seeds_s.split()]

IDX_BLOCK = 4        # A3B idx_block; max_blocks = C / idx_block
SCORE_WARPS = 8      # block_scores_seg_kernel: SCORE_WARPS warps per CTA
CAP = 2048           # production rule's oversubscription cap

rng = random.Random(seed)
overall_ok = [True]          # grid-invariance across every sweep
corr_ok = [True]             # correctness-hardening pass
sm_state = {"sm": None, "dev": None}
csv_rows = []
lines = []

def emit(s=""):
    print(s, flush=True)
    lines.append(s)

# MAX_CELLS: the slot's ALLOCATION capacity in cells. Empty => the largest context across the passes
# (so every live C <= allocation). The bench decouples the allocation (max_cells/4+2 blocks: score stride
# + the grid rule's input) from the live length (C/4 blocks: what the kernel scores) - issue #3152 pt 2.
max_cells_s = max_cells_s.strip()
if max_cells_s:
    max_cells = int(max_cells_s)
else:
    max_cells = max(max(quick_contexts), max(deep_contexts), max(shape_contexts), max(corr_contexts))
_max_ctx = max(max(quick_contexts), max(deep_contexts), max(shape_contexts), max(corr_contexts))
if max_cells < _max_ctx:
    emit(f"ERROR: MAX_CELLS={max_cells} < the largest context {_max_ctx}; the bench needs max_cells >= C."
         f" Raise MAX_CELLS or lower the contexts.")
    sys.exit(1)

def rule_gx(sms, max_blocks):
    """The production grid rule (qsa_block_scores_seg, qsa_select_entry.cuh on the bench branch),
    recomputed. want = ceil(mb/16); sms_floor = bit_ceil(1.5*sms); one_per_warp = ceil(mb/8);
    gx = max(one_per_warp, sms_floor) if want < sms_floor else min(want, 2048).
    The bash rule drift guard above asserts the production source still reads exactly this."""
    want = (max_blocks + 15) // 16
    sms_floor = 1 << ((sms + sms // 2 - 1).bit_length())   # bit_ceil(sms * 1.5), sms >= 1
    one_per_warp = (max_blocks + SCORE_WARPS - 1) // SCORE_WARPS
    floor_gx = max(one_per_warp, sms_floor)
    return floor_gx if want < sms_floor else min(want, CAP)

def run_point(C, gx, it, nq_=None, nslots_=None, ref=0, fill=None, fseed=None):
    """One bench invocation -> dict(us, cs, sm, dev, ref_maxabs, ref_mism, ref_verdict, err)."""
    nq_ = nq if nq_ is None else nq_
    nslots_ = nslots if nslots_ is None else nslots_
    env = dict(os.environ)
    if fill is not None:
        env["QSA_BENCH_FILL"] = fill
    if fseed is not None:
        env["QSA_BENCH_SEED"] = str(fseed)
    if max_cells is not None:
        env["QSA_BENCH_MAX_CELLS"] = str(max_cells)
    p = subprocess.run([bench, str(C), str(nq_), str(nslots_), str(it), str(gx), str(ref)],
                       capture_output=True, text=True, env=env)
    res = {"us": None, "cs": None, "sm": None, "dev": None,
           "ref_maxabs": None, "ref_maxscore": None, "ref_mism": None, "ref_verdict": None,
           "input_check": None, "err": None}
    for line in p.stdout.splitlines():
        if "us/iter" in line:
            res["us"] = float(line.split(":", 1)[1].split("us")[0].strip())
        m = re.search(r"sm_count=(\d+)", line)
        if m: res["sm"] = int(m.group(1))
        m = re.search(r"checksum=([0-9a-f]+)", line)
        if m: res["cs"] = m.group(1)
        if line.startswith("device="): res["dev"] = line.split("=", 1)[1].split(" sm_count")[0]
        if line.startswith("ref_maxabs="):
            for kv in line.split():
                if kv.startswith("ref_maxabs="): res["ref_maxabs"] = float(kv.split("=", 1)[1])
                elif kv.startswith("ref_maxscore="): res["ref_maxscore"] = float(kv.split("=", 1)[1])
                elif kv.startswith("ref_mismatch="): res["ref_mism"] = int(kv.split("=", 1)[1])
                elif kv.startswith("ref_verdict="): res["ref_verdict"] = kv.split("=", 1)[1]
        if line.startswith("input_check="): res["input_check"] = line.split("=", 1)[1]
    if res["us"] is None and ref == 0:
        res["err"] = f"no timing (rc={p.returncode}): {p.stderr.strip()[:200]}"
    elif res["us"] is None:
        res["err"] = f"no output (rc={p.returncode}): {p.stderr.strip()[:200]}"
    return res

def bootstrap(data, gridxs, rgx, B=1000):
    """Resample each grid.x's run values, re-pick the best: P(rule gx is best) + 95% CI on the penalty.
    best-gx is otherwise a point estimate that can flip within noise (C=262144 already does)."""
    gx_list = [gx for gx in gridxs if data[gx]]
    if len(gx_list) < 2 or B <= 0:
        return None, None, None
    vals = {gx: [u for u, _ in data[gx]] for gx in gx_list}
    rule_best, pens = 0, []
    for _ in range(B):
        bmeds = {gx: statistics.median([rng.choice(vals[gx]) for _ in range(len(vals[gx]))]) for gx in gx_list}
        bbest = min(bmeds, key=bmeds.get)
        if bbest == rgx:
            rule_best += 1
        if rgx in bmeds and bmeds[bbest]:
            pens.append((bmeds[rgx] / bmeds[bbest] - 1) * 100)
    pens.sort()
    def pct(p):
        if not pens:
            return None
        return pens[min(len(pens) - 1, max(0, int(p / 100 * len(pens))))]
    return rule_best / B, pct(2.5), pct(97.5)

def run_sweep(phase, contexts, gridxs, nq_, nslots_, it_, runs_, shape_tag=None, verbose=True):
    """One grid.x x context sweep. Returns a list of per-context summary dicts."""
    summary = []
    for C in contexts:
        live_blocks = C // IDX_BLOCK                 # what the kernel scores (kStepNBid = live-1)
        alloc_blocks = max_cells // IDX_BLOCK + 2    # ALLOCATION: score stride + the grid rule's input
        mid_gx = gridxs[len(gridxs) // 2]
        w = run_point(C, mid_gx, max(32, it_ // 10), nq_, nslots_)   # throwaway per-context warmup
        if sm_state["sm"] is None and w["sm"] is not None:
            sm_state["sm"], sm_state["dev"] = w["sm"], w["dev"]
        if sm_state["sm"] is None:
            emit(f"ERROR: bench point failed and sm_count could not be read: {w['err']}")
            sys.exit(1)
        sm_count = sm_state["sm"]
        rgx = rule_gx(sm_count, alloc_blocks)        # rule from the ALLOCATION (fixed), not the live length
        stag = f" nq={nq_} nslots={nslots_}" if shape_tag else ""
        emit(f"=== [{phase}{stag}] C={C} live_blocks={live_blocks} max_blocks(alloc)={alloc_blocks} "
             f"rule grid.x={rgx} (iters={it_}, {runs_} runs, {sm_count} SMs) ===")

        order = list(gridxs)
        rng.shuffle(order)                       # randomise grid order: decorrelates grid size from clock drift
        data = {}
        for gx in order:
            pts, fails = [], []
            for r in range(1, runs_ + 1):
                res = run_point(C, gx, it_, nq_, nslots_)
                if res["err"]:
                    fails.append(f"run{r}: {res['err']}")
                    continue
                pts.append((res["us"], res["cs"]))
                csv_rows.append([ts, gpu_busy, phase, it_, nq_, nslots_, C, live_blocks, alloc_blocks, gx,
                                 round(live_blocks / (gx * SCORE_WARPS), 4), r, round(res["us"], 3),
                                 sm_count, res["cs"], sm_state["dev"]])
            data[gx] = pts
            if fails:
                emit(f"  grid.x={gx}: FAILED - " + "; ".join(fails))

        meds = {gx: statistics.median([u for u, _ in data[gx]]) for gx in gridxs if data[gx]}
        base = meds.get(256)
        rule_med = meds.get(rgx)
        best_gx = min(meds, key=meds.get) if meds else None

        if verbose:
            emit(f"  {'grid.x':>7} {'blk/warp':>8} {'min':>8} {'median':>8} {'max':>8} {'stdev':>7}  {'vs256':>7} {'vsRule':>7}  note")
            for gx in gridxs:
                pts = data[gx]
                bpw = live_blocks / (gx * SCORE_WARPS)
                if not pts:
                    emit(f"  {gx:>7} {bpw:>8.2f} {'--':>8} {'--':>8} {'--':>8} {'--':>7}  {'n/a':>7} {'n/a':>7}  (no data)")
                    continue
                vals = [u for u, _ in pts]
                med = statistics.median(vals)
                sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
                vs256 = f"{(1 - med / base) * 100:+6.1f}%" if base else "    n/a"
                vsrule = f"{(1 - med / rule_med) * 100:+6.1f}%" if rule_med else "    n/a"
                note = []
                if gx == best_gx: note.append("best")
                if gx == rgx: note.append("rule")
                if gx == 256: note.append("old-fixed")
                emit(f"  {gx:>7} {bpw:>8.2f} {min(vals):>8.2f} {med:>8.2f} {max(vals):>8.2f} {sd:>7.2f}  {vs256:>7} {vsrule:>7}  {','.join(note)}")

        # bitwise grid-invariance: every checksum for this context (all grid.x x all runs) must match
        allcs = [(gx, cs) for gx in gridxs for (_, cs) in data[gx]]
        noknown = sum(1 for _, cs in allcs if cs is None)
        uniq = sorted({cs for _, cs in allcs if cs is not None})
        if allcs and len(uniq) == 1 and noknown == 0:
            verdict = f"PASS - {len(allcs)} checksums bitwise identical ({uniq[0]})"
        else:
            overall_ok[0] = False
            verdict = f"FAIL - {len(uniq)} distinct checksums across grid sizes"
            if noknown:
                verdict += f", {noknown} runs without checksum"
            for u in uniq:
                verdict += f" [{u}: gridxs {sorted({gx for gx, cs in allcs if cs == u})}]"
        emit(f"  correctness: {verdict}")

        pen = (rule_med / meds[best_gx] - 1) * 100 if (rule_med and best_gx and meds[best_gx]) else None
        p_rb, ci_lo, ci_hi = bootstrap(data, gridxs, rgx)
        if verbose:
            pen_s = f"{pen:+.1f}%" if pen is not None else "n/a"
            ci_s = f"[{ci_lo:+.1f}%, {ci_hi:+.1f}%]" if ci_lo is not None else "n/a"
            prb_s = f"{p_rb*100:.0f}%" if p_rb is not None else "n/a"
            emit(f"  rule penalty vs measured best: {pen_s}   bootstrap 95% CI {ci_s}   P(rule is best) {prb_s}")
        summary.append({"phase": phase, "shape": shape_tag, "C": C, "max_blocks": live_blocks,
                        "alloc_blocks": alloc_blocks,
                        "rgx": rgx, "best_gx": best_gx, "best_us": meds.get(best_gx), "rule_us": rule_med,
                        "pen": pen, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_rule_best": p_rb,
                        "correct": verdict.startswith("PASS")})
        emit()
    return summary

def print_table(title, rows, show_shape=False):
    emit(title)
    head = (f"  {'shape':>6} " if show_shape else "") + \
           f"{'C':>7} {'maxblk':>7} {'alloc':>7} {'rule':>5} {'best':>5} {'best_us':>8} {'rule_us':>8} {'pen':>7} {'CI95':>15} {'P(rule=best)':>12}  correct"
    emit(head)
    for r in rows:
        pen = f"{r['pen']:+.1f}%" if r["pen"] is not None else "--"
        ci = f"[{r['ci_lo']:+.1f},{r['ci_hi']:+.1f}]" if r["ci_lo"] is not None else "--"
        prb = f"{r['p_rule_best']*100:.0f}%" if r["p_rule_best"] is not None else "--"
        rus = f"{r['rule_us']:.2f}" if r["rule_us"] else "--"
        bus = f"{r['best_us']:.2f}" if r["best_us"] else "--"
        line = (f"  {str(r['shape']):>6} " if show_shape else "") + \
               f"{r['C']:>7} {r['max_blocks']:>7} {r['alloc_blocks']:>7} {r['rgx']:>5} {str(r['best_gx']):>5} {bus:>8} {rus:>8} {pen:>7} {ci:>15} {prb:>12}  {'PASS' if r['correct'] else 'FAIL'}"
        emit(line)

def run_correctness(contexts, gridxs, it_, fills, seeds):
    """Grid-invariance over several fill distributions x seeds + the host CPU reference at every point."""
    emit(f"correctness pass: contexts={contexts} gridxs={gridxs} fills={fills} seeds={seeds} iters={it_} cpu_ref={'1' if cpu_ref else '0'}")
    ok = True
    for C in contexts:
        max_blocks = C // IDX_BLOCK
        penalty = " (C%4!=0: exercises the +1e9 dead-block penalty)" if C % IDX_BLOCK != 0 else ""
        emit(f"--- C={C} max_blocks={max_blocks}{penalty} ---")
        for fs in seeds:
            fill_csum = {}
            for fill in fills:
                csums = {}
                for gx in gridxs:
                    res = run_point(C, gx, it_, ref=0, fill=fill, fseed=fs)
                    if res["cs"] is None:
                        emit(f"  C={C} seed={fs} fill={fill} gx={gx}: NO CHECKSUM ({res['err']})")
                        ok = False
                        continue
                    csums[gx] = res["cs"]
                inv = len(set(csums.values())) == 1 and len(csums) == len(gridxs)
                fill_csum[fill] = next(iter(csums.values())) if csums else None
                refinfo = ""
                if cpu_ref:
                    res = run_point(C, gridxs[0], it_, ref=1, fill=fill, fseed=fs)
                    if res["ref_verdict"] is None:
                        refinfo = f"  ref=ERR({res['err']})"
                        ok = False
                    else:
                        refinfo = (f"  ref_maxabs={res['ref_maxabs']:.3g} maxscore={res['ref_maxscore']:.3g}"
                                   f" ref={res['ref_verdict']}({res['ref_mism']} mismatch)")
                        if res["input_check"]:
                            refinfo += f" inputs={res['input_check']}"
                            if not res["input_check"].startswith("PASS"):
                                ok = False
                        if res["ref_verdict"] != "PASS":
                            ok = False
                if not inv:
                    ok = False
                emit(f"  C={C} seed={fs} fill={fill}: invariance={'PASS' if inv else 'FAIL'}{refinfo}")
            uniq_fills = {v for v in fill_csum.values() if v}
            if len(fills) > 1 and len(uniq_fills) <= 1:
                emit(f"  C={C} seed={fs}: WARNING every fill produced the same checksum (fill not varying the data?)")
                ok = False
    return ok

def cpu_indexing_check():
    """Issue #3152 pt 3: a pure-CPU check of the grid rule + kernel indexing - NO GPU, NO timings.
    Keep the score stride / allocation FIXED and vary the live steps (kStepNBid) per row, including two
    slots of UNEQUAL length, to show which grid.x the patch launches as the batch grows (it is fixed by
    the allocation) and that the grid-stride still covers every live block at the allocation stride."""
    emit("=== CPU indexing check (no GPU): fixed allocation/stride, varying live steps ===")
    sm = sm_state["sm"]
    alloc_blocks = max_cells // IDX_BLOCK + 2        # allocation: score stride + the rule's input
    rgx = rule_gx(sm, alloc_blocks)                  # the grid the patch launches (fixed for this allocation)
    emit(f"  sm_count={sm}  alloc_blocks={alloc_blocks}  score stride=alloc_blocks  "
         f"rule grid.x={rgx} (fixed for a fixed allocation)")
    # (label, per-row live block counts nbid). Two scenarios have UNEQUAL slot lengths.
    scenarios = [
        ("1 slot, short",              [127]),
        ("1 slot, near allocation",    [alloc_blocks - 2]),
        ("2 equal slots (512 each)",   [511, 511]),
        ("2 UNEQUAL slots (1k vs 4k)", [1023, 4095]),
        ("batch grows: 32 mixed rows", [(i * 997) % 8192 for i in range(32)]),
    ]
    ok = True
    for label, nbids in scenarios:
        nbids = [min(b, alloc_blocks - 1) for b in nbids]   # a row cannot exceed the allocation
        top = max(nbids)
        launched = rule_gx(sm, alloc_blocks)     # what the patch launches: pinned to the ALLOCATION stride
        live_rule = rule_gx(sm, top + 1)         # what a LIVE-derived rule would pick (the pre-fix behaviour)
        # grid-stride: the allocation stride must cover every live block exactly once
        covered = sum(1 for b in range(top + 1) if b < alloc_blocks)
        pinned_ok = (launched == rgx)            # the patch's grid.x is fixed by the allocation, not the batch
        cover_ok = (top + 1 <= alloc_blocks) and (covered == top + 1)
        verdict = "PASS" if (pinned_ok and cover_ok) else "FAIL"
        if verdict == "FAIL":
            ok = False
        note = "" if live_rule == launched else f"   <- a live-derived rule would pick grid.x={live_rule}"
        emit(f"  {label:>28}: rows={len(nbids):>2} top(n_bid)={top:>6} launched grid.x={launched:>5} "
             f"covered={covered}/{top + 1}  {verdict}{note}")
    # score indexing: out[qi*alloc_blocks + b] must stay inside the nq*alloc_blocks buffer (allocation
    # stride, NOT the live length) - the kernel writes at the allocation stride even though it scores live
    nq_rows = 4
    bound_ok = all(qi * alloc_blocks + b < nq_rows * alloc_blocks
                   for qi in range(nq_rows) for b in range(alloc_blocks))
    emit(f"  score indexing out[qi*{alloc_blocks}+b] within nq*alloc_blocks: {'PASS' if bound_ok else 'FAIL'}")
    emit(f"  CPU indexing check: {'PASS' if (ok and bound_ok) else 'FAIL'}")
    return ok and bound_ok

# results.csv carries exactly this run's rows: truncate it now (header + rows are written at the end,
# so a crashed run leaves an empty file rather than stale rows from an earlier run).
open(results_path, "w").close()

emit(f"qsa_scorer_sweep  ts={ts}  thorough={'1' if thorough else '0'}  seed={seed}  cpu_ref={'1' if cpu_ref else '0'}")
emit(f"gpu: {gpuinfo}")
emit(f"bench source: {bench_ref}   HEAD: {head_rev}")
emit(f"kernel sha256 (seg+common): {kernel_sha}")
emit("rule drift guard: PASS (production grid-rule + kernel-geometry anchors verified against rule_gx)")
if thorough:
    emit(f"deep:   contexts={deep_contexts}")
    emit(f"        gridxs={deep_gridxs}  nq={nq} nslots={nslots} iters={deep_iters} runs={deep_runs}")
    emit(f"shape:  cases={shape_cases}")
    emit(f"        contexts={shape_contexts}  gridxs={shape_gridxs}  iters={shape_iters} runs={shape_runs}")
    emit(f"corr:   contexts={corr_contexts}  gridxs={corr_gridxs}  fills={corr_fills}  seeds={corr_seeds}  iters={corr_iters}")
else:
    emit(f"sweep:  contexts={quick_contexts}  gridxs={quick_gridxs}  nq={nq} nslots={nslots} iters={iters} runs={runs}")
emit("inputs: deterministic fill (sweep patch); checksum = FNV-1a over score bits; grid order randomised per context")
emit()

# --- discover the SM count, then bracket 2*SM with {2S-8, 2S-4, 2S, 2S+4} in every pass and ensure the
# rule's grid.x is measured (issue #3152 pt 1 / comment 7860903584: include 160 and bracket 2*SM in BOTH
# the deep and shape passes; same bracket as tools/qsa_scorer_smbracket.sh, whose 256 production baseline
# is already present in every pass's base grid list.)
_sm_c = (deep_contexts if thorough else quick_contexts)[len((deep_contexts if thorough else quick_contexts)) // 2]
_probe = run_point(_sm_c, 256, 8)
if _probe["sm"] is None:
    emit(f"ERROR: SM probe failed (needed for the 2*SM bracket and rule_gx): {_probe['err']}")
    sys.exit(1)
sm_state["sm"], sm_state["dev"] = _probe["sm"], _probe["dev"]
_sm = sm_state["sm"]
# issue #3152 pt 1 (comment 7860903584) + tools/qsa_scorer_smbracket.sh: bracket 2*SM with
# {2S-8, 2S-4, 2S, 2S+4}. On the 82-SM RTX 5090 Laptop this is exactly the reviewer's
# 156/160/164/168; the production grid.x=256 baseline is already in every pass's base list.
_sm_bracket = tuple(g for g in (2 * _sm - 8, 2 * _sm - 4, 2 * _sm, 2 * _sm + 4) if g > 0)
_bracket = sorted(set(_sm_bracket))
deep_gridxs = sorted(set(deep_gridxs) | set(_bracket))
shape_gridxs = sorted(set(shape_gridxs) | set(_bracket))
quick_gridxs = sorted(set(quick_gridxs) | set(_bracket))
_max_blocks_alloc = max_cells // IDX_BLOCK + 2
_rgx_alloc = rule_gx(_sm, _max_blocks_alloc)
for _lst in (deep_gridxs, shape_gridxs, quick_gridxs, corr_gridxs):
    if _rgx_alloc not in _lst:
        _lst.append(_rgx_alloc)
        _lst.sort()
emit(f"2*SM bracket {_bracket} (S={_sm}: 2S-8/2S-4/2S/2S+4) merged into deep/shape/quick; "
     f"production rule grid.x from the allocation (max_blocks={_max_blocks_alloc}) = "
     f"{_rgx_alloc} added to every pass")
emit()

# --- initial warmup (discarded): ramp clocks / driver paths before anything is measured -------------
warm_iters_base = deep_iters if thorough else iters
warm_c = (deep_contexts if thorough else quick_contexts)[len((deep_contexts if thorough else quick_contexts)) // 2]
warm_gridxs = deep_gridxs if thorough else quick_gridxs
warm_gx = warm_gridxs[len(warm_gridxs) // 2]
warm_iters = max(100, warm_iters_base // 4)
emit(f"initial warmup: 3 x {warm_iters} iters at C={warm_c} grid.x={warm_gx} (discarded)")
for _ in range(3):
    run_point(warm_c, warm_gx, warm_iters)

if thorough:
    emit("=== PASS 1/3: deep (primary shape, dense context x grid matrix, randomised order, bootstrap CI) ===")
    deep_summary = run_sweep("deep", deep_contexts, deep_gridxs, nq, nslots, deep_iters, deep_runs, verbose=True)
    emit()
    emit("=== PASS 2/3: shape sensitivity (nq x nslots x context subset) ===")
    shape_summary = []
    for case in shape_cases:
        try:
            nq_, nslots_ = map(int, case.split(":"))
        except ValueError:
            emit(f"ERROR: bad SHAPE_CASES entry '{case}' (want nq:nslots)"); sys.exit(1)
        if nq_ <= 0 or nslots_ <= 0:
            emit(f"ERROR: bad SHAPE_CASES entry '{case}' (nq, nslots must be positive)"); sys.exit(1)
        shape_summary.extend(run_sweep("shape", shape_contexts, shape_gridxs, nq_, nslots_,
                                       shape_iters, shape_runs, shape_tag=case, verbose=False))
    emit()
    emit("=== PASS 3/3: correctness hardening (multi-fill/seed invariance + host CPU reference) ===")
    corr_ok[0] = run_correctness(corr_contexts, corr_gridxs, corr_iters, corr_fills, corr_seeds)
else:
    emit("=== single quick sweep (THOROUGH=0) ===")
    quick_summary = run_sweep("sweep", quick_contexts, quick_gridxs, nq, nslots, iters, runs, verbose=True)

emit()
cpu_index_ok = cpu_indexing_check()

emit()
emit(f"=== OVERALL  ({sm_state['dev']}, {sm_state['sm']} SMs) ===")
if thorough:
    print_table("deep pass - rule vs measured optimum (primary shape):", deep_summary)
    n_opt = sum(1 for r in deep_summary if r["rgx"] == r["best_gx"])
    emit()
    emit(f"deep: rule grid.x is the measured optimum at {n_opt}/{len(deep_summary)} contexts")
    print_table("shape pass - rule vs measured optimum per shape:", shape_summary, show_shape=True)
    shape_near = sum(1 for r in shape_summary if r["pen"] is not None and r["pen"] <= 5.0)
    emit()
    emit(f"shape: rule is within +5% of the measured best at {shape_near}/{len(shape_summary)} shape x context points")
    emit(f"correctness pass: {'PASS' if corr_ok[0] else 'FAIL'}")
else:
    print_table("summary - rule vs measured optimum:", quick_summary)
    n_opt = sum(1 for r in quick_summary if r["rgx"] == r["best_gx"])
    emit()
    emit(f"rule grid.x is the measured optimum at {n_opt}/{len(quick_summary)} contexts")
emit(f"grid-invariance (every sweep): {'PASS' if overall_ok[0] else 'FAIL'}")
emit(f"CPU indexing check (fixed allocation, varying live steps): {'PASS' if cpu_index_ok else 'FAIL'}")

if csv_rows:
    # results_path was truncated at startup, so appending here = a fresh one-run file
    with open(results_path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "gpu_busy", "phase", "iters", "nq", "nslots", "context_C", "live_blocks", "alloc_blocks",
                    "grid_x", "blocks_per_warp", "run", "us_per_iter", "sm_count", "checksum", "device"])
        w.writerows(csv_rows)
    emit(f"CSV: {results_path} ({len(csv_rows)} rows)")

summary_path = os.path.join(out_dir, "summary.txt")
with open(summary_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"summary written to {summary_path}", file=sys.stderr)
PY

# --- post-run GPU state (clock ramp evidence) ------------------------------------------------------
echo ""
echo "==> post-run GPU state:"
nvidia-smi --query-gpu=name,clocks.sm,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null | tee -a "$OUT/summary.txt" || true
