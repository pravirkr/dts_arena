#include "dts/bank.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cub/cub.cuh>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include "core/cpu_trials.hpp"
#include "cuda/cuda_utils.cuh"
#include "cuda/scratch_pool.cuh"
#include "cuda/scorers_cuda.cuh"
#include "dts/keyed_rng.hpp"
#include "dts/scorer.hpp"

namespace dts {

namespace cuda {

namespace {

struct AboveThreshold {
    const float* scores{nullptr};
    float threshold{0.0F};
    __device__ __forceinline__ bool operator()(uint32_t i) const {
        return scores[i] > threshold;
    }
};

struct NonZeroByte {
    const uint8_t* flags{nullptr};
    __device__ __forceinline__ bool operator()(uint32_t i) const {
        return flags[i] != 0U;
    }
};

struct PositiveFloat {
    __device__ __forceinline__ bool operator()(float x) const {
        return x > 0.0F;
    }
};

// The folds before the first stage: one segment.
__global__ void init_folds_eval_kernel(float* __restrict__ out_folds,
                                       TrialSimParams p,
                                       TrialBlock trials) {
    const uint32_t row = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (row >= trials.rows()) {
        return;
    }
    const uint32_t branch = trials.first_branch + (row / trials.ntrials);
    const uint32_t trial  = trials.first_trial + (row % trials.ntrials);
    const float scale     = (branch == 1U) ? p.bias_snr : 0.0F;
    TrialNoiseStream rng(p.seed, 0U, 0U, branch, trial, p.normal_lut, 1.0F,
                         p.use_philox != 0U);
    auto* out4 = reinterpret_cast<float4*>(
        out_folds + (static_cast<uint64_t>(row) * p.nbins_padded));
    const auto* prof4 = reinterpret_cast<const float4*>(p.profile);
    for (uint32_t j = 0; j < p.nbins_padded / 4U; ++j) {
        const float4 noise = rng.next4();
        const float4 prof  = prof4[j];
        out4[j]            = make_float4(
            fmaf(prof.x, scale, noise.x), fmaf(prof.y, scale, noise.y),
            fmaf(prof.z, scale, noise.z), fmaf(prof.w, scale, noise.w));
    }
}

// Red noise: adds a segment of coloured noise to every trial, one warp each.
// @p in_folds may be null (the first segment, noise purpose 0).
__global__ void red_segment_kernel(const float* __restrict__ in_folds,
                                   const uint32_t* __restrict__ n_in,
                                   const float* __restrict__ red_kernel,
                                   float* __restrict__ out_folds,
                                   TrialSimParams p,
                                   TrialBlock trials,
                                   uint32_t stage) {
    __shared__ alignas(16) float s_white[(kStageBlock / 32U) * 1024U];
    const uint64_t row = grid_row<32U>();
    if (row >= trials.rows()) {
        return;
    }
    const uint32_t lane   = threadIdx.x & 31U;
    const auto irel       = static_cast<uint32_t>(row / trials.ntrials);
    const auto slot       = static_cast<uint32_t>(row % trials.ntrials);
    const uint32_t branch = trials.first_branch + irel;
    const TrialKey key{stage, branch, trials.first_trial + slot};
    const float* in_row = nullptr;
    if (in_folds != nullptr) {
        const uint32_t nsurv = n_in[branch];
        if (nsurv == 0U) {
            return;
        }
        const uint32_t src = __shfl_sync(
            0xFFFFFFFFU, lane == 0U ? source_slot(p, key, slot, nsurv) : 0U, 0);
        in_row =
            in_folds + (((static_cast<uint64_t>(irel) * trials.ntrials) + src) *
                        p.nbins_padded);
    }
    float* white = s_white + ((threadIdx.x / 32U) * 1024U);
    auto* white4 = reinterpret_cast<float4*>(white);
    TrialNoiseStream rng(p.seed, in_folds != nullptr ? 2U : 0U, stage, branch,
                         key.trial, p.normal_lut, 1.0F, p.use_philox != 0U,
                         lane);
    for (uint32_t j = lane; j < p.nbins_padded / 4U; j += 32U) {
        white4[j] = rng.next4();
        rng.skip_other_lanes();
    }
    __syncwarp();
    const float scale = (branch == 1U) ? p.bias_snr : 0.0F;
    float* out_row    = out_folds + (row * p.nbins_padded);
    for (uint32_t j = lane; j < p.nbins_padded; j += 32U) {
        if (j >= p.nbins) {
            out_row[j] = 0.0F;
            continue;
        }
        float acc = 0.0F;
        for (uint32_t m = 0; m < p.nbins; ++m) {
            acc = fmaf(red_kernel[(j >= m) ? j - m : j + p.nbins - m], white[m],
                       acc);
        }
        acc        = fmaf(p.profile[j], scale, acc);
        out_row[j] = in_row != nullptr ? in_row[j] + acc : acc;
    }
}

// Scores @p nrows stored profiles of p.nbins values, p.nbins_padded apart, one
// warp each. With @p n_in, the rows of an extinct branch (of @p ntrials rows,
// numbered from @p first_branch) score -FLT_MAX.
template <bool kWlse, bool kSfuExp>
__global__ void score_rows_kernel(const float* __restrict__ folds,
                                  const uint32_t* __restrict__ n_in,
                                  float* __restrict__ scores,
                                  TrialSimParams p,
                                  uint32_t nrows,
                                  uint32_t ntrials,
                                  uint32_t first_branch,
                                  float inv_stdnoise) {
    __shared__ alignas(16) float s_prefix[(kStageBlock / 32U) * 1024U];
    const uint64_t row = grid_row<32U>();
    if (row >= nrows) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31U;
    if (n_in != nullptr && n_in[first_branch + (row / ntrials)] == 0U) {
        if (lane == 0U) {
            scores[row] = -FLT_MAX;
        }
        return;
    }
    const float* fold = folds + (row * p.nbins_padded);
    float* prefix     = s_prefix + ((threadIdx.x / 32U) * 1024U);
    for (uint32_t j = lane; j < ((p.nbins + 3U) & ~3U); j += 32U) {
        prefix[j] = j < p.nbins ? fold[j] : 0.0F;
    }
    warp_prefix_sum(reinterpret_cast<float4*>(prefix), (p.nbins + 3U) / 4U,
                    lane);
    const float score =
        score_prefix<32U, kWlse, kSfuExp>(prefix, p, inv_stdnoise, lane);
    if (lane == 0U) {
        scores[row] = score;
    }
}

void score_rows(const float* folds,
                const uint32_t* n_in,
                float* scores,
                const TrialSimParams& p,
                bool wlse,
                bool sfu_exp,
                uint32_t nrows,
                uint32_t ntrials,
                uint32_t first_branch,
                float inv_stdnoise,
                cudaStream_t stream) {
    const auto launch = [&]<bool kWlse, bool kSfuExp>() {
        score_rows_kernel<kWlse, kSfuExp>
            <<<stage_grid<32U>(nrows), kStageBlock, 0, stream>>>(
                folds, n_in, scores, p, nrows, ntrials, first_branch,
                inv_stdnoise);
    };
    if (!wlse) {
        launch.template operator()<false, false>();
    } else if (sfu_exp) {
        launch.template operator()<true, true>();
    } else {
        launch.template operator()<true, false>();
    }
    check_last_cuda_error("score_rows_kernel");
}

__global__ void gather_folds_kernel(const float* __restrict__ src_folds,
                                    const uint32_t* __restrict__ idx,
                                    const uint32_t* __restrict__ n_sel,
                                    float* __restrict__ dst_folds,
                                    uint32_t ntrials,
                                    uint32_t nbins_padded,
                                    uint32_t nbranches) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t tot = nbranches * ntrials;
    if (tid >= tot) {
        return;
    }
    const uint32_t branch = tid / ntrials;
    const uint32_t slot   = tid % ntrials;
    if (slot >= n_sel[branch]) {
        return;
    }
    const uint32_t src_slot = idx[(branch * ntrials) + slot];
    const auto* s4          = reinterpret_cast<const float4*>(
        src_folds +
        (static_cast<uint64_t>((branch * ntrials) + src_slot) * nbins_padded));
    auto* d4 = reinterpret_cast<float4*>(
        dst_folds +
        (static_cast<uint64_t>((branch * ntrials) + slot) * nbins_padded));
    const uint32_t vc = nbins_padded / 4U;
    for (uint32_t j = 0; j < vc; ++j) {
        d4[j] = s4[j];
    }
}

__global__ void genealogy_parent_kernel(const uint32_t* __restrict__ idx,
                                        const uint32_t* __restrict__ n_sel,
                                        uint32_t* __restrict__ parent_out,
                                        uint64_t seed,
                                        uint32_t next_stage,
                                        uint32_t ntrials,
                                        uint8_t use_philox) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    const uint32_t nsurv = n_sel[0];
    if (nsurv == 0U) {
        parent_out[t] = kInvalidIndex;
        return;
    }
    if (t < nsurv) {
        parent_out[t] = idx[t];
    } else {
        const float u =
            eval_uniform_dev(seed, 3U, next_stage, 0U, 0U, t, use_philox != 0U);
        parent_out[t] = idx[survivor_slot(u, nsurv)];
    }
}

template <uint32_t kBlock>
__global__ void evaluate_finalize_kernel(const float* __restrict__ cur_out,
                                         const float* __restrict__ stage_scores,
                                         const uint32_t* __restrict__ n_sel,
                                         float* __restrict__ cur_in,
                                         uint32_t* __restrict__ n_out,
                                         uint32_t ntrials,
                                         uint32_t nbins_padded,
                                         uint32_t nbranches) {
    const uint32_t nsurv0 = n_sel[0];
    if (threadIdx.x == 0U) {
        n_out[0] = nsurv0;
        if (nbranches > 1U) {
            n_out[1] = n_sel[1];
        }
    }
    if (nsurv0 != 0U) {
        return;
    }
    // No noise survivor: the best trial is kept in slot 0, counted as one.
    __shared__ float s_val[kBlock];
    __shared__ uint32_t s_idx[kBlock];
    float best_v    = -FLT_MAX;
    uint32_t best_i = 0U;
    for (uint32_t i = threadIdx.x; i < ntrials; i += kBlock) {
        const float v = stage_scores[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (uint32_t s = kBlock / 2U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) {
            const float ov    = s_val[threadIdx.x + s];
            const uint32_t oi = s_idx[threadIdx.x + s];
            if (ov > s_val[threadIdx.x] ||
                (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    const uint32_t winner = s_idx[0];
    if (threadIdx.x == 0U) {
        n_out[0] = 1U;
    }
    for (uint32_t j = threadIdx.x; j < nbins_padded; j += kBlock) {
        cur_in[j] = cur_out[(static_cast<uint64_t>(winner) * nbins_padded) + j];
    }
}

__global__ void union_audit_init_kernel(uint8_t* __restrict__ alive,
                                        uint32_t* __restrict__ root,
                                        uint32_t ntrials) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    alive[t] = 3U;
    root[t]  = t;
}

__global__ void union_audit_mark_kernel(const float* __restrict__ scores,
                                        const uint8_t* __restrict__ alive_in,
                                        const uint32_t* __restrict__ root_in,
                                        const uint32_t* __restrict__ n_in,
                                        uint8_t* __restrict__ stage_alive,
                                        uint32_t* __restrict__ stage_root,
                                        float th0,
                                        float th1,
                                        uint64_t seed,
                                        uint32_t stage,
                                        uint32_t ntrials,
                                        uint8_t use_philox) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    const uint32_t nsurv = n_in[0];
    if (nsurv == 0U) {
        stage_alive[t] = 0U;
        stage_root[t]  = 0U;
        return;
    }
    uint32_t src = t;
    if (t >= nsurv) {
        const float u =
            eval_uniform_dev(seed, 3U, stage, 0U, 0U, t, use_philox != 0U);
        src = survivor_slot(u, nsurv);
    }
    const float sc = scores[t];
    const uint8_t pass =
        static_cast<uint8_t>((sc > th0 ? 1U : 0U) | (sc > th1 ? 2U : 0U));
    stage_alive[t] = static_cast<uint8_t>(alive_in[src] & pass);
    stage_root[t]  = root_in[src];
}

__global__ void
union_audit_compact_meta_kernel(const uint8_t* __restrict__ stage_alive,
                                const uint32_t* __restrict__ stage_root,
                                const uint32_t* __restrict__ idx,
                                const uint32_t* __restrict__ n_sel,
                                uint8_t* __restrict__ alive_in,
                                uint32_t* __restrict__ root_in,
                                uint32_t* __restrict__ n_in,
                                uint32_t ntrials) {
    const uint32_t t     = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t nsurv = n_sel[0];
    if (t == 0U) {
        n_in[0] = nsurv;
    }
    if (t >= nsurv || t >= ntrials) {
        return;
    }
    const uint32_t src = idx[t];
    alive_in[t]        = stage_alive[src];
    root_in[t]         = stage_root[src];
}

__global__ void bank_margins_kernel(const float* __restrict__ scores,
                                    const float* __restrict__ thresholds,
                                    float* __restrict__ margins,
                                    uint32_t nstages,
                                    uint32_t ntrials) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    float m = FLT_MAX;
    for (uint32_t s = 0; s < nstages; ++s) {
        m = fminf(m, scores[(static_cast<uint64_t>(s) * ntrials) + t] -
                         thresholds[s]);
    }
    margins[t] = m;
}

__global__ void bank_survivor_minima_kernel(const float* __restrict__ scores,
                                            const float* __restrict__ margins,
                                            float* __restrict__ minima,
                                            uint32_t nstages,
                                            uint32_t ntrials) {
    const uint32_t s = blockIdx.x;
    if (s >= nstages) {
        return;
    }
    __shared__ float s_min[256];
    float local_min  = FLT_MAX;
    const float* row = scores + (static_cast<uint64_t>(s) * ntrials);
    for (uint32_t t = threadIdx.x; t < ntrials; t += blockDim.x) {
        if (margins[t] > 0.0F) {
            local_min = fminf(local_min, row[t]);
        }
    }
    s_min[threadIdx.x] = local_min;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            s_min[threadIdx.x] =
                fminf(s_min[threadIdx.x], s_min[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        minima[s] = s_min[0];
    }
}

// dst[k] = src[idx[k]] for k < n_sel[0].
__global__ void gather_u32_kernel(const uint32_t* __restrict__ src,
                                  const uint32_t* __restrict__ idx,
                                  const uint32_t* __restrict__ n_sel,
                                  uint32_t* __restrict__ dst) {
    const uint32_t k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k < n_sel[0]) {
        dst[k] = src[idx[k]];
    }
}

template <typename T, typename A> T* raw(thrust::device_vector<T, A>& v) {
    return thrust::raw_pointer_cast(v.data());
}
template <typename T, typename A>
const T* raw(const thrust::device_vector<T, A>& v) {
    return thrust::raw_pointer_cast(v.data());
}

ScratchAllocator<uint8_t> scratch_of(ScratchPool& pool) {
    return ScratchAllocator<uint8_t>(&pool);
}

void synchronize(cudaStream_t stream) {
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize failed");
}

/// Copies @p n values to the host; complete after synchronize(stream).
template <typename T>
void download(T* dst, const T* src, SizeType n, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost,
                               stream),
               "cudaMemcpyAsync failed");
}

/// Threads of every one-thread-per-item kernel, and the grid of @p n items.
constexpr uint32_t kBlock = 256;
dim3 grid_of(uint32_t n) { return dim3((n + kBlock - 1U) / kBlock); }

/// Ordered device-wide selection of the indices in [0, n), n <= max_n, that
/// satisfy a predicate. Must outlive the work it enqueued.
template <typename Pred> class IndexSelector {
public:
    IndexSelector(uint32_t max_n,
                  cudaStream_t stream,
                  const ScratchAllocator<uint8_t>& scratch)
        : m_stream(stream),
          m_temp(scratch) {
        select(max_n, Pred{}, nullptr, nullptr); // only sizes the scratch
        m_temp.resize(m_temp_bytes);
    }

    void select(uint32_t n, Pred pred, uint32_t* idx, uint32_t* n_sel) {
        void* temp = m_temp.empty() ? nullptr : raw(m_temp);
        check_cuda(cub::DeviceSelect::If(temp, m_temp_bytes,
                                         thrust::counting_iterator<uint32_t>(0),
                                         idx, n_sel, n, pred, m_stream),
                   "cub::DeviceSelect::If failed");
    }

    [[nodiscard]] size_t bytes() const { return m_temp_bytes; }

private:
    cudaStream_t m_stream;
    size_t m_temp_bytes{0};
    ScratchVector<uint8_t> m_temp;
};

/// Canonical boxcars, and their (positive, negative) WLSE priors if any.
struct BoxTables {
    std::vector<BoxWidth> widths;
    std::vector<float2> priors;
    SizeType max_k{1};
};
BoxTables make_box_tables(std::span<const SizeType> widths,
                          std::span<const float> wlse_priors,
                          SizeType nbins) {
    BoxTables out;
    const auto plan = build_canonical_widths(widths, nbins);
    out.max_k       = plan.max_k;
    for (const auto& e : plan.entries) {
        const float h = std::sqrt(static_cast<float>(nbins - e.k) /
                                  static_cast<float>(nbins * e.k));
        const float b =
            static_cast<float>(e.k) * h / static_cast<float>(nbins - e.k);
        out.widths.push_back({.w = e.k, .hb = h + b, .b = b, .flags = e.flags});
        if (!wlse_priors.empty()) {
            const auto prior = [&](uint8_t need, int32_t iw) {
                return ((e.flags & need) != 0U && iw >= 0)
                           ? wlse_priors[static_cast<SizeType>(iw)]
                           : 0.0F;
            };
            out.priors.push_back(make_float2(prior(kCanonNeedPos, e.pos_iw),
                                             prior(kCanonNeedNeg, e.neg_iw)));
        }
    }
    return out;
}

/// SignalBank kept on the device: only the margins go to the host.
class DeviceSignalBank final : public SignalBank {
public:
    DeviceSignalBank(int device_id,
                     SizeType nstages,
                     SizeType n,
                     std::shared_ptr<ScratchPool> pool)
        : m_device_id(device_id),
          m_nstages(nstages),
          m_n(n),
          m_pool(std::move(pool)),
          m_device(std::make_unique<Device>(m_pool.get())) {}

    ~DeviceSignalBank() override {
        free_on_device(m_device_id, [this] { m_device.reset(); });
    }

    SizeType size() const override { return m_n; }

    std::vector<float>
    margins(std::span<const float> thresholds) const override {
        const CudaSetDeviceGuard guard(m_device_id);
        const CudaStream stream;
        compute_margins(thresholds, stream);
        std::vector<float> out(m_n);
        download(out.data(), raw(m_device->margins), m_n, stream);
        synchronize(stream);
        return out;
    }

    std::vector<float>
    survivor_minima(std::span<const float> thresholds) const override {
        const CudaSetDeviceGuard guard(m_device_id);
        const CudaStream stream;
        compute_margins(thresholds, stream);
        ScratchVector<float> minima(m_nstages, scratch_of(*m_pool));
        bank_survivor_minima_kernel<<<static_cast<uint32_t>(m_nstages), kBlock,
                                      0, stream>>>(
            raw(m_device->scores), raw(m_device->margins), raw(minima),
            static_cast<uint32_t>(m_nstages), static_cast<uint32_t>(m_n));
        check_last_cuda_error("bank_survivor_minima_kernel");
        std::vector<float> out(m_nstages);
        download(out.data(), raw(minima), m_nstages, stream);
        synchronize(stream);
        return out;
    }

    /// Stage-major scores, filled by CudaBankEngine::simulate_h1_device().
    ScratchVector<float>& scores() { return m_device->scores; }

private:
    struct Device {
        explicit Device(ScratchPool* pool)
            : scores(ScratchAllocator<float>(pool)),
              thresholds(ScratchAllocator<float>(pool)),
              margins(ScratchAllocator<float>(pool)) {}

        ScratchVector<float> scores;
        ScratchVector<float> thresholds;
        ScratchVector<float> margins;
    };

    void compute_margins(std::span<const float> thresholds,
                         cudaStream_t stream) const {
        if (thresholds.size() != m_nstages) {
            throw std::invalid_argument(
                "DeviceSignalBank: one threshold per stage");
        }
        auto& d      = *m_device;
        const auto n = static_cast<uint32_t>(m_n);
        d.thresholds.assign(thresholds.begin(), thresholds.end());
        d.margins.resize(m_n);
        bank_margins_kernel<<<grid_of(n), kBlock, 0, stream>>>(
            raw(d.scores), raw(d.thresholds), raw(d.margins),
            static_cast<uint32_t>(m_nstages), n);
        check_last_cuda_error("bank_margins_kernel");
    }

    int m_device_id;
    SizeType m_nstages;
    SizeType m_n;
    std::shared_ptr<ScratchPool> m_pool; ///< outlives the vectors
    std::unique_ptr<Device> m_device;
};

class CudaBankEngine final : public BankEngine {
public:
    CudaBankEngine(const ThresholdProblem& prob, const BankConfig& cfg)
        : m_prob((prob.validate(1), prob)),
          m_device_id(cfg.device_id),
          m_use_philox(cfg.cuda_rng == CudaRngMode::kPhilox),
          m_nstages(prob.nstages()),
          m_pool(std::make_shared<ScratchPool>(cfg.device_id)) {
        const bool pulsar = is_pulsar_mode(prob.score_mode);
        m_signal = pulsar ? make_signal_model(prob) : make_scalar_model(prob);
        m_nbins           = pulsar ? prob.nbins : m_signal.profile.size();
        m_nbins_padded    = (m_nbins + 3U) & ~SizeType{3};
        BoxTables boxes;
        if (pulsar) {
            boxes =
                make_box_tables(m_signal.widths, m_signal.wlse_priors, m_nbins);
        }
        m_wmax = boxes.max_k;
        // RegScorer reads the lengths up to its WMAX <= 64.
        std::vector<BoxWidth> by_len(std::max<SizeType>(m_wmax + 1U, 65));
        for (const auto& box : boxes.widths) {
            by_len[box.w] = box;
        }
        const auto red_kernel = detail::red_noise_kernel(
            m_nbins, prob.red_noise_alpha, prob.red_noise_q);
        const auto lut = rng::NormalSampler::lut();

        const CudaSetDeviceGuard guard(m_device_id);
        m_device             = std::make_unique<DeviceData>();
        m_device->profile    = padded_profile(m_signal.profile);
        m_device->widths     = boxes.widths;
        m_device->by_len     = by_len;
        m_device->priors     = boxes.priors;
        m_device->red_kernel = red_kernel;
        m_device->normal_lut.assign(lut.begin(), lut.end());
    }

    ~CudaBankEngine() override {
        free_on_device(m_device_id, [this] { m_device.reset(); });
    }

    Exec exec() const noexcept override { return Exec::kCuda; }
    const ThresholdProblem& problem() const noexcept override { return m_prob; }
    SizeType nstages() const noexcept override { return m_nstages; }
    SizeType nbins() const noexcept override { return m_nbins; }
    float bias_snr() const noexcept override { return m_signal.bias_snr; }
    float profile_s0() const noexcept override { return m_signal.s0; }
    std::span<const float> profile() const noexcept override {
        return m_signal.profile;
    }
    std::span<const SizeType> widths() const noexcept override {
        return m_signal.widths;
    }
    std::span<const float> wlse_priors() const noexcept override {
        return m_signal.wlse_priors;
    }

    void reset_telemetry() const noexcept override {
        m_syncs.store(0, std::memory_order_relaxed);
        m_peak_vram.store(0, std::memory_order_relaxed);
    }

    Telemetry telemetry() const noexcept override {
        Telemetry t;
        t.host_gpu_syncs  = m_syncs.load(std::memory_order_relaxed);
        t.peak_vram_bytes = m_peak_vram.load(std::memory_order_relaxed);
        return t;
    }

    std::shared_ptr<void> keep_scratch() const override {
        return ScratchPool::keep(m_pool);
    }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        const CudaSetDeviceGuard guard(m_device_id);
        return h1_scores(raw(m_device->profile), m_signal.bias_snr, ntrials,
                         seed);
    }

    std::vector<float>
    simulate_h1_scores_for_profile(std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const override {
        const float bias = custom_bias(custom_profile, target_snr);
        const CudaSetDeviceGuard guard(m_device_id);
        const thrust::device_vector<float> profile(
            padded_profile(custom_profile));
        return h1_scores(raw(profile), bias, ntrials, seed);
    }

    std::unique_ptr<SignalBank> make_signal_bank(SizeType ntrials,
                                                 uint64_t seed) const override {
        const CudaSetDeviceGuard guard(m_device_id);
        return h1_bank(raw(m_device->profile), m_signal.bias_snr, ntrials,
                       seed);
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::h1_margins_above");
        const CudaSetDeviceGuard guard(m_device_id);
        const float* profile = raw(m_device->profile);
        if (!prunes_h1()) {
            m_syncs.fetch_add(1, std::memory_order_relaxed);
            return h1_bank(profile, m_signal.bias_snr, ntrials, seed)
                ->margins(thresholds);
        }
        const CudaStream stream;
        ScratchVector<float> margins(scratch_of(*m_pool));
        h1_margins_device(profile, m_signal.bias_snr, thresholds, min_margin,
                          ntrials, seed, stream, margins);
        std::vector<float> out(ntrials);
        download(out.data(), raw(margins), ntrials, stream);
        sync(stream);
        return out;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::count_h1_survivors");
        const CudaSetDeviceGuard guard(m_device_id);
        return count_survivors(raw(m_device->profile), m_signal.bias_snr,
                               thresholds, ntrials, seed);
    }

    SizeType
    count_h1_survivors_for_profile(std::span<const float> thresholds,
                                   std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::count_h1_survivors_for_profile");
        const float bias = custom_bias(custom_profile, target_snr);
        const CudaSetDeviceGuard guard(m_device_id);
        const thrust::device_vector<float> profile(
            padded_profile(custom_profile));
        return count_survivors(raw(profile), bias, thresholds, ntrials, seed);
    }

    std::vector<StageState> evaluate_schedule(std::span<const float> thresholds,
                                              SizeType ntrials,
                                              uint64_t seed,
                                              bool h0_only) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::evaluate_schedule");
        const TrialBlock trials{.ntrials   = static_cast<uint32_t>(ntrials),
                                .nbranches = h0_only ? 1U : 2U};
        const CudaSetDeviceGuard guard(m_device_id);
        const CudaStream stream;
        const auto counts =
            run_schedule(thresholds, trials, seed, stream, nullptr);

        std::vector<StageState> states(m_nstages);
        StageState prev = StageState::initial();
        const auto n    = static_cast<float>(ntrials);
        for (SizeType s = 0; s < m_nstages; ++s) {
            const uint32_t c0 = counts[2 * (s + 1)];
            const uint32_t c1 =
                h0_only ? trials.ntrials : counts[(2 * (s + 1)) + 1];
            states[s] = prev.gen_next(thresholds[s], static_cast<float>(c0) / n,
                                      static_cast<float>(c1) / n,
                                      m_prob.branching_pattern[s]);
            prev      = states[s];
            if (c1 == 0U) {
                break;
            }
        }
        return states;
    }

    NoiseGenealogy simulate_h0_genealogy(std::span<const float> thresholds,
                                         SizeType ntrials,
                                         uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::simulate_h0_genealogy");
        const TrialBlock trials{.ntrials = static_cast<uint32_t>(ntrials)};
        const CudaSetDeviceGuard guard(m_device_id);
        const CudaStream stream;
        NoiseGenealogy out;
        out.ntrials = ntrials;
        const auto counts =
            run_schedule(thresholds, trials, seed, stream, &out);
        out.pass_rate.resize(m_nstages);
        for (SizeType s = 0; s < m_nstages; ++s) {
            out.pass_rate[s] = static_cast<double>(counts[2 * (s + 1)]) /
                               static_cast<double>(ntrials);
        }
        // Without a survivor every trial continues the best one.
        for (SizeType s = 0; s + 1 < m_nstages; ++s) {
            uint32_t* row = out.parent.data() + (s * ntrials);
            if (row[0] == kInvalidIndex) {
                const float* sc = out.scores.data() + (s * ntrials);
                std::fill_n(row, ntrials,
                            static_cast<uint32_t>(
                                std::max_element(sc, sc + ntrials) - sc));
            }
        }
        return out;
    }

    PairedAuditResult paired_union_audit(std::span<const float> base,
                                         std::span<const float> trial,
                                         double r,
                                         double w_terminal,
                                         SizeType ntrials,
                                         uint64_t seed) const override {
        check_schedule(base, m_nstages, ntrials,
                       "CudaBankEngine::paired_union_audit");
        check_schedule(trial, m_nstages, ntrials,
                       "CudaBankEngine::paired_union_audit");
        PairedAuditAccumulator acc(m_prob.branching_pattern, r, w_terminal,
                                   ntrials);
        const auto n        = static_cast<uint32_t>(ntrials);
        const SizeType rows = ntrials * m_nbins_padded;
        const TrialBlock trials{.ntrials = n};

        const CudaSetDeviceGuard guard(m_device_id);
        const CudaStream stream;
        const auto scratch = scratch_of(*m_pool);
        ScratchVector<float> folds(rows, scratch);
        ScratchVector<float> next(rows, scratch);
        ScratchVector<float> scores(ntrials, scratch);
        ScratchVector<uint32_t> idx(ntrials, scratch);
        ScratchVector<uint32_t> n_sel(1, scratch);
        ScratchVector<uint32_t> n_in(2, n, scratch);
        ScratchVector<uint8_t> alive_in(ntrials, scratch);
        ScratchVector<uint32_t> root_in(ntrials, scratch);
        ScratchVector<uint8_t> alive(m_nstages * ntrials, scratch);
        ScratchVector<uint32_t> root(m_nstages * ntrials, scratch);
        IndexSelector<NonZeroByte> selector(n, stream, scratch);
        record_vram((2 * rows + ntrials) * sizeof(float) +
                    (m_nstages * ntrials * (1 + sizeof(uint32_t))) +
                    selector.bytes());

        init_folds(trials, raw(m_device->profile), m_signal.bias_snr, seed,
                   raw(folds), stream);
        union_audit_init_kernel<<<grid_of(n), kBlock, 0, stream>>>(
            raw(alive_in), raw(root_in), n);
        check_last_cuda_error("union_audit_init_kernel");
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            score_stage(trials, raw(m_device->profile), m_signal.bias_snr,
                        istage, seed, raw(folds), raw(n_in), raw(next),
                        raw(scores), stream);
            uint8_t* stage_alive = raw(alive) + (istage * ntrials);
            uint32_t* stage_root = raw(root) + (istage * ntrials);
            union_audit_mark_kernel<<<grid_of(n), kBlock, 0, stream>>>(
                raw(scores), raw(alive_in), raw(root_in), raw(n_in),
                stage_alive, stage_root, base[istage], trial[istage], seed,
                static_cast<uint32_t>(istage), n, m_use_philox ? 1U : 0U);
            check_last_cuda_error("union_audit_mark_kernel");
            if (istage + 1 == m_nstages) {
                break;
            }
            selector.select(n, NonZeroByte{stage_alive}, raw(idx), raw(n_sel));
            gather_survivors(trials, raw(next), raw(idx), raw(n_sel),
                             raw(folds), stream);
            union_audit_compact_meta_kernel<<<grid_of(n), kBlock, 0, stream>>>(
                stage_alive, stage_root, raw(idx), raw(n_sel), raw(alive_in),
                raw(root_in), raw(n_in), n);
            check_last_cuda_error("union_audit_compact_meta_kernel");
        }

        std::vector<uint8_t> alive_h(alive.size());
        std::vector<uint32_t> root_h(root.size());
        download(alive_h.data(), raw(alive), alive_h.size(), stream);
        download(root_h.data(), raw(root), root_h.size(), stream);
        sync(stream);
        for (SizeType s = 0; s < m_nstages; ++s) {
            if (acc.add_stage(
                    s, std::span(alive_h).subspan(s * ntrials, ntrials),
                    std::span(root_h).subspan(s * ntrials, ntrials)) == 0) {
                break;
            }
        }
        return acc.finish();
    }

private:
    /// Up to this many bins an unpruned bank is faster than dropping trials.
    static constexpr SizeType kMaxUnprunedBins = 128;
    /// Both fold buffers of an H1 simulation stay within this size.
    static constexpr SizeType kH1ChunkBytes = SizeType{64} << 20U;
    /// Stages between two compactions of the pruned H1 trials.
    static constexpr SizeType kCompactPeriod = 8;

    /// Device constants of every simulation.
    struct DeviceData {
        thrust::device_vector<float> profile; ///< nbins_padded values
        thrust::device_vector<BoxWidth> widths;
        thrust::device_vector<BoxWidth> by_len;  ///< w == 0: not a width
        thrust::device_vector<float2> priors;    ///< WLSE modes only
        thrust::device_vector<float> red_kernel; ///< red noise only
        thrust::device_vector<float> normal_lut;
    };

    std::vector<float> padded_profile(std::span<const float> profile) const {
        std::vector<float> out(m_nbins_padded, 0.0F);
        std::ranges::copy(profile, out.begin());
        return out;
    }

    float custom_bias(std::span<const float> profile, float target_snr) const {
        if (!is_pulsar_mode(m_prob.score_mode)) {
            throw std::invalid_argument(
                "CudaBankEngine: a custom profile requires a pulsar mode");
        }
        if (profile.size() != m_nbins) {
            throw std::invalid_argument(
                "CudaBankEngine: profile length != nbins");
        }
        return custom_profile_bias(profile, m_signal.widths, target_snr,
                                   m_nstages);
    }

    void sync(cudaStream_t stream) const {
        synchronize(stream);
        m_syncs.fetch_add(1, std::memory_order_relaxed);
    }

    void record_vram(uint64_t bytes) const noexcept {
        uint64_t cur = m_peak_vram.load(std::memory_order_relaxed);
        while (bytes > cur && !m_peak_vram.compare_exchange_weak(
                                  cur, bytes, std::memory_order_relaxed)) {
        }
    }

    bool red_noise() const { return !m_device->red_kernel.empty(); }
    bool prunes_h1() const {
        return m_nbins > kMaxUnprunedBins && !red_noise();
    }

    template <typename F> void with_scorer(F&& f) const {
        dispatch_scorer(m_prob.score_mode, m_nbins, m_nbins_padded, m_wmax,
                        m_prob.wlse_sfu_exp, std::forward<F>(f));
    }

    TrialSimParams make_params(const float* profile,
                               float bias,
                               SizeType istage,
                               uint64_t seed) const {
        const auto& d   = *m_device;
        const bool wlse = is_wlse_mode(m_prob.score_mode);
        return {
            .profile      = profile,
            .normal_lut   = raw(d.normal_lut),
            .widths       = raw(d.widths),
            .box_by_len   = raw(d.by_len),
            .wlse_priors  = wlse ? raw(d.priors) : nullptr,
            .nbins        = static_cast<uint32_t>(m_nbins),
            .nbins_padded = static_cast<uint32_t>(m_nbins_padded),
            .nwidths      = static_cast<uint32_t>(d.widths.size()),
            .wlse_nwidths = static_cast<uint32_t>(m_signal.widths.size()),
            .bias_snr     = bias,
            .nseg         = static_cast<float>(istage + 2),
            .wlse_tau  = wlse ? wlse_stage_tau(m_prob.snr_final, istage,
                                               m_nstages, m_prob.wlse_tau_scale)
                              : 1.0F,
            .double_c2 = m_signal.double_c2,
            .seed      = seed,
            .use_double = m_prob.score_mode == ScoreMode::kDoubleBoxcarGlrt
                              ? uint8_t{1}
                              : uint8_t{0},
            .use_philox = m_use_philox ? uint8_t{1} : uint8_t{0},
        };
    }

    void init_folds(const TrialBlock& trials,
                    const float* profile,
                    float bias,
                    uint64_t seed,
                    float* folds,
                    cudaStream_t stream) const {
        const auto params = make_params(profile, bias, 0, seed);
        if (red_noise()) {
            add_red_segment(trials, params, 0, nullptr, nullptr, folds, stream);
            return;
        }
        init_folds_eval_kernel<<<grid_of(trials.rows()), kBlock, 0, stream>>>(
            folds, params, trials);
        check_last_cuda_error("init_folds_eval_kernel");
    }

    void add_red_segment(const TrialBlock& trials,
                         const TrialSimParams& params,
                         SizeType istage,
                         const float* in,
                         const uint32_t* n_in,
                         float* out,
                         cudaStream_t stream) const {
        red_segment_kernel<<<stage_grid<32U>(trials.rows()), kStageBlock, 0,
                             stream>>>(in, n_in, raw(m_device->red_kernel), out,
                                       params, trials,
                                       static_cast<uint32_t>(istage));
        check_last_cuda_error("red_segment_kernel");
    }

    /// Adds a segment to every trial and scores it. The first n_in[branch]
    /// rows of @p in survived the last stage; the others are resampled from
    /// them.
    void score_stage(const TrialBlock& trials,
                     const float* profile,
                     float bias,
                     SizeType istage,
                     uint64_t seed,
                     const float* in,
                     const uint32_t* n_in,
                     float* out,
                     float* scores,
                     cudaStream_t stream) const {
        const auto params = make_params(profile, bias, istage, seed);
        if (red_noise()) {
            add_red_segment(trials, params, istage, in, n_in, out, stream);
            score_rows(out, n_in, scores, params,
                       is_wlse_mode(m_prob.score_mode), m_prob.wlse_sfu_exp,
                       trials.rows(), trials.ntrials, trials.first_branch,
                       1.0F / std::sqrt(params.nseg), stream);
            return;
        }
        with_scorer([&]<typename Scorer>() {
            ScorerLaunch<Scorer>::evaluate_stage(stream, in, n_in, out, scores,
                                                 params, trials,
                                                 static_cast<uint32_t>(istage));
        });
        check_last_cuda_error("evaluate_stage_kernel");
    }

    /// Moves the selected rows of every branch to its front.
    void gather_survivors(const TrialBlock& trials,
                          const float* folds,
                          const uint32_t* idx,
                          const uint32_t* n_sel,
                          float* compacted,
                          cudaStream_t stream) const {
        gather_folds_kernel<<<grid_of(trials.rows()), kBlock, 0, stream>>>(
            folds, idx, n_sel, compacted, trials.ntrials,
            static_cast<uint32_t>(m_nbins_padded), trials.nbranches);
        check_last_cuda_error("gather_folds_kernel");
    }

    /// Runs @p trials through the schedule. Returns the survivors (noise,
    /// signal) before the first stage and after every stage; the noise branch
    /// never dies out (see evaluate_finalize_kernel). With @p genealogy (noise
    /// only) also the scores and parents of every stage.
    std::vector<uint32_t> run_schedule(std::span<const float> thresholds,
                                       const TrialBlock& trials,
                                       uint64_t seed,
                                       cudaStream_t stream,
                                       NoiseGenealogy* genealogy) const {
        const uint32_t n     = trials.ntrials;
        const uint32_t nrows = trials.rows();
        const SizeType size  = static_cast<SizeType>(nrows) * m_nbins_padded;
        const SizeType kept  = genealogy != nullptr ? m_nstages : 1;
        const auto scratch = scratch_of(*m_pool);
        ScratchVector<float> folds(size, scratch);
        ScratchVector<float> next(size, scratch);
        ScratchVector<float> scores(kept * nrows, scratch);
        ScratchVector<uint32_t> parent(
            genealogy != nullptr ? kept * nrows : 0, scratch);
        ScratchVector<uint32_t> idx(nrows, scratch);
        ScratchVector<uint32_t> n_sel(2, scratch);
        ScratchVector<uint32_t> counts(2 * (m_nstages + 1), n, scratch);
        IndexSelector<AboveThreshold> selector(n, stream, scratch);
        record_vram((2 * size + scores.size()) * sizeof(float) +
                    (parent.size() * sizeof(uint32_t)) + selector.bytes());

        init_folds(trials, raw(m_device->profile), m_signal.bias_snr, seed,
                   raw(folds), stream);
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const SizeType row   = genealogy != nullptr ? istage * nrows : 0;
            float* stage_scores  = raw(scores) + row;
            const uint32_t* n_in = raw(counts) + (2 * istage);
            uint32_t* n_out      = raw(counts) + (2 * (istage + 1));
            score_stage(trials, raw(m_device->profile), m_signal.bias_snr,
                        istage, seed, raw(folds), n_in, raw(next), stage_scores,
                        stream);
            for (uint32_t b = 0; b < trials.nbranches; ++b) {
                selector.select(
                    n,
                    AboveThreshold{stage_scores + (b * n), thresholds[istage]},
                    raw(idx) + (b * n), raw(n_sel) + b);
            }
            if (genealogy != nullptr && istage + 1 < m_nstages) {
                genealogy_parent_kernel<<<grid_of(n), kBlock, 0, stream>>>(
                    raw(idx), raw(n_sel), raw(parent) + row, seed,
                    static_cast<uint32_t>(istage + 1), n,
                    m_use_philox ? 1U : 0U);
                check_last_cuda_error("genealogy_parent_kernel");
            }
            gather_survivors(trials, raw(next), raw(idx), raw(n_sel),
                             raw(folds), stream);
            evaluate_finalize_kernel<kBlock><<<1, kBlock, 0, stream>>>(
                raw(next), stage_scores, raw(n_sel), raw(folds), n_out, n,
                static_cast<uint32_t>(m_nbins_padded), trials.nbranches);
            check_last_cuda_error("evaluate_finalize_kernel");
        }

        std::vector<uint32_t> counts_h(counts.size());
        download(counts_h.data(), raw(counts), counts_h.size(), stream);
        if (genealogy != nullptr) {
            genealogy->scores.resize(scores.size());
            genealogy->parent.resize(parent.size());
            download(genealogy->scores.data(), raw(scores), scores.size(),
                     stream);
            download(genealogy->parent.data(), raw(parent), parent.size(),
                     stream);
        }
        sync(stream);
        return counts_h;
    }

    /// Trials per chunk of an H1 simulation, within kH1ChunkBytes.
    SizeType h1_chunk_trials(SizeType ntrials) const {
        const SizeType per_trial = 2 * m_nbins_padded * sizeof(float);
        return std::min(ntrials, std::bit_floor(std::max<SizeType>(
                                     kH1ChunkBytes / per_trial, 256)));
    }

    /// Unpruned stage-major H1 scores in @p matrix, complete on return.
    void simulate_h1_device(const float* profile,
                            float bias,
                            SizeType ntrials,
                            uint64_t seed,
                            cudaStream_t stream,
                            ScratchVector<float>& matrix) const {
        if (ntrials < 1 || ntrials > (SizeType{1} << 20U)) {
            throw std::invalid_argument(
                "CudaBankEngine: ntrials must be in [1, 2^20]");
        }
        // Chunks of trials bound the fold buffers and do not change the
        // scores.
        const SizeType chunk = h1_chunk_trials(ntrials);
        const auto scratch = scratch_of(*m_pool);
        ScratchVector<float> folds_a(chunk * m_nbins_padded, scratch);
        ScratchVector<float> folds_b(chunk * m_nbins_padded, scratch);
        matrix.resize(m_nstages * ntrials);
        record_vram((matrix.size() + (2 * chunk * m_nbins_padded)) *
                    sizeof(float));
        // Nothing is pruned: every row survives.
        const ScratchVector<uint32_t> n_in(2, static_cast<uint32_t>(chunk),
                                           scratch);
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const TrialBlock trials{
                .ntrials =
                    static_cast<uint32_t>(std::min(chunk, ntrials - offset)),
                .first_branch = 1,
                .first_trial  = static_cast<uint32_t>(offset)};
            float* in  = raw(folds_a);
            float* out = raw(folds_b);
            init_folds(trials, profile, bias, seed, in, stream);
            for (SizeType istage = 0; istage < m_nstages; ++istage) {
                score_stage(trials, profile, bias, istage, seed, in, raw(n_in),
                            out, raw(matrix) + (istage * ntrials) + offset,
                            stream);
                std::swap(in, out);
            }
        }
        // The fold buffers are freed on return.
        sync(stream);
    }

    std::vector<float> h1_scores(const float* profile,
                                 float bias,
                                 SizeType ntrials,
                                 uint64_t seed) const {
        const CudaStream stream;
        ScratchVector<float> matrix(scratch_of(*m_pool));
        simulate_h1_device(profile, bias, ntrials, seed, stream, matrix);
        std::vector<float> out(matrix.size());
        download(out.data(), raw(matrix), out.size(), stream);
        sync(stream);
        return out;
    }

    std::unique_ptr<DeviceSignalBank> h1_bank(const float* profile,
                                              float bias,
                                              SizeType ntrials,
                                              uint64_t seed) const {
        auto bank =
            std::make_unique<DeviceSignalBank>(m_device_id, m_nstages, ntrials,
                                               m_pool);
        const CudaStream stream;
        simulate_h1_device(profile, bias, ntrials, seed, stream,
                           bank->scores());
        return bank;
    }

    SizeType count_survivors(const float* profile,
                             float bias,
                             std::span<const float> thresholds,
                             SizeType ntrials,
                             uint64_t seed) const {
        if (!prunes_h1()) {
            m_syncs.fetch_add(1, std::memory_order_relaxed);
            return static_cast<SizeType>(std::ranges::count_if(
                h1_bank(profile, bias, ntrials, seed)->margins(thresholds),
                [](float m) { return m > 0.0F; }));
        }
        const CudaStream stream;
        ScratchVector<float> margins(scratch_of(*m_pool));
        h1_margins_device(profile, bias, thresholds, 0.0F, ntrials, seed,
                          stream, margins);
        m_syncs.fetch_add(1, std::memory_order_relaxed);
        return static_cast<SizeType>(
            thrust::count_if(thrust::cuda::par.on(stream), margins.begin(),
                             margins.end(), PositiveFloat{}));
    }

    /// H1 margins with early pruning: a trial stops when its running margin
    /// falls to @p min_margin; the margins above it are those of the unpruned
    /// simulation. Complete on return.
    void h1_margins_device(const float* profile,
                           float bias,
                           std::span<const float> thresholds,
                           float min_margin,
                           SizeType ntrials,
                           uint64_t seed,
                           cudaStream_t stream,
                           ScratchVector<float>& margins) const {
        const auto policy    = thrust::cuda::par.on(stream);
        const SizeType chunk = h1_chunk_trials(ntrials);
        const auto scratch = scratch_of(*m_pool);
        ScratchVector<float> folds_a(chunk * m_nbins_padded, scratch);
        ScratchVector<float> folds_b(chunk * m_nbins_padded, scratch);
        ScratchVector<uint32_t> active_trial(chunk, scratch);
        ScratchVector<uint32_t> next_trial(chunk, scratch);
        ScratchVector<uint32_t> next_slot(chunk, scratch);
        ScratchVector<uint8_t> keep(chunk, scratch);
        ScratchVector<uint32_t> n_sel(1, scratch);
        margins.resize(ntrials);
        thrust::fill(policy, margins.begin(), margins.end(), FLT_MAX);
        IndexSelector<NonZeroByte> selector(static_cast<uint32_t>(chunk),
                                            stream, scratch);
        record_vram(((2 * chunk * m_nbins_padded) + ntrials) * sizeof(float) +
                    (chunk * ((3 * sizeof(uint32_t)) + 1)) + selector.bytes());

        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const TrialBlock trials{
                .ntrials =
                    static_cast<uint32_t>(std::min(chunk, ntrials - offset)),
                .first_branch = 1,
                .first_trial  = static_cast<uint32_t>(offset)};
            float* in           = raw(folds_a);
            float* out          = raw(folds_b);
            uint32_t* trial_in  = raw(active_trial);
            uint32_t* trial_out = raw(next_trial);
            uint32_t n_active   = trials.ntrials;
            // The fold of each active trial after a compaction (nullptr: its
            // own slot).
            const uint32_t* slots = nullptr;
            init_folds(trials, profile, bias, seed, in, stream);
            thrust::sequence(policy, active_trial.begin(),
                             active_trial.begin() + n_active, 0U);
            for (SizeType istage = 0; istage < m_nstages && n_active > 0U;
                 ++istage) {
                const auto params = make_params(profile, bias, istage, seed);
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::h1_pruned_stage(
                        stream, in, out, slots, trial_in, raw(margins),
                        raw(keep), params, n_active,
                        static_cast<uint32_t>(istage), trials.first_trial,
                        thresholds[istage], min_margin);
                });
                check_last_cuda_error("h1_pruned_stage_kernel");
                std::swap(in, out);
                slots = nullptr;
                if ((istage + 1) % kCompactPeriod == 0 &&
                    istage + 1 < m_nstages) {
                    selector.select(n_active, NonZeroByte{raw(keep)},
                                    raw(next_slot), raw(n_sel));
                    gather_u32_kernel<<<grid_of(n_active), kBlock, 0, stream>>>(
                        trial_in, raw(next_slot), raw(n_sel), trial_out);
                    check_last_cuda_error("gather_u32_kernel");
                    std::swap(trial_in, trial_out);
                    download(&n_active, raw(n_sel), 1, stream);
                    sync(stream);
                    slots = raw(next_slot);
                }
            }
        }
        // The fold buffers are freed on return.
        sync(stream);
    }

    ThresholdProblem m_prob;
    int m_device_id{0};
    bool m_use_philox{false};
    SizeType m_nstages{0};
    SizeType m_nbins{1};
    SizeType m_nbins_padded{4};
    SizeType m_wmax{1};
    SignalModel m_signal;
    std::shared_ptr<ScratchPool> m_pool;
    std::unique_ptr<DeviceData> m_device;
    mutable std::atomic<uint64_t> m_syncs{0};
    mutable std::atomic<uint64_t> m_peak_vram{0};
};

} // namespace

} // namespace cuda

std::unique_ptr<BankEngine> make_bank_cuda(const ThresholdProblem& problem,
                                           const BankConfig& config) {
    // Around the whole construction: when it throws, what it allocated is
    // freed on its own device.
    const cuda::CudaSetDeviceGuard guard(config.device_id);
    return std::make_unique<cuda::CudaBankEngine>(problem, config);
}

std::vector<float> score_profiles_cuda(std::span<const float> folds,
                                       SizeType nprofiles,
                                       SizeType nbins,
                                       std::span<const SizeType> widths,
                                       ScoreMode mode,
                                       float stdnoise,
                                       float wlse_tau,
                                       std::span<const float> wlse_priors,
                                       bool wlse_sfu_exp,
                                       int device_id) {
    if (folds.size() != nprofiles * nbins || nbins > 1024) {
        throw std::invalid_argument("score_profiles_cuda: invalid shape");
    }
    if (!is_pulsar_mode(mode)) {
        throw std::invalid_argument(
            "score_profiles_cuda: requires a pulsar ScoreMode");
    }
    if (nprofiles == 0) {
        return {};
    }
    const bool wlse = is_wlse_mode(mode);
    const bool twin = mode == ScoreMode::kDoubleBoxcarGlrt;
    const auto priors =
        wlse ? compute_wlse_priors(nbins, widths, mode, wlse_priors)
             : std::vector<float>{};
    const auto boxes = cuda::make_box_tables(widths, priors, nbins);

    const cuda::CudaSetDeviceGuard guard(device_id);
    const cuda::CudaStream stream;
    const thrust::device_vector<float> folds_d(folds.begin(), folds.end());
    const thrust::device_vector<cuda::BoxWidth> widths_d(boxes.widths);
    const thrust::device_vector<float2> priors_d(boxes.priors);
    thrust::device_vector<float> scores_d(nprofiles);
    const cuda::TrialSimParams params{
        .widths       = cuda::raw(widths_d),
        .wlse_priors  = wlse ? cuda::raw(priors_d) : nullptr,
        .nbins        = static_cast<uint32_t>(nbins),
        .nbins_padded = static_cast<uint32_t>(nbins),
        .nwidths      = static_cast<uint32_t>(boxes.widths.size()),
        .wlse_nwidths = static_cast<uint32_t>(widths.size()),
        .wlse_tau     = wlse_tau,
        .double_c2    = twin ? lookup_double_c2(nbins, widths) : 0.0F,
        .use_double   = twin ? uint8_t{1} : uint8_t{0},
    };
    const auto n = static_cast<uint32_t>(nprofiles);
    cuda::score_rows(cuda::raw(folds_d), nullptr, cuda::raw(scores_d), params,
                     wlse, wlse_sfu_exp, n, n, 0U, 1.0F / stdnoise, stream);
    std::vector<float> out(nprofiles);
    cuda::download(out.data(), cuda::raw(scores_d), nprofiles, stream);
    cuda::synchronize(stream);
    return out;
}

} // namespace dts
