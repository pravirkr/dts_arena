#include "dts/bank.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/scorer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/std/limits>
#include <limits>
#include <stdexcept>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <vector>

#include "cuda/cuda_utils.cuh"
#include "cuda/scorers_cuda.cuh"

namespace dts {

namespace cuda {

namespace {

struct AboveThreshold {
    const float* scores;
    float threshold;
    __device__ __forceinline__ bool operator()(uint32_t i) const {
        return scores[i] > threshold;
    }
};

struct NonZeroByte {
    const uint8_t* flags;
    __device__ __forceinline__ bool operator()(uint32_t i) const {
        return flags[i] != 0U;
    }
};

__global__ void init_folds_eval_kernel(float* __restrict__ out_folds,
                                       const float* __restrict__ profile,
                                       const float* __restrict__ normal_lut,
                                       uint32_t nbins_padded,
                                       float bias_snr,
                                       float var_init,
                                       uint64_t seed,
                                       uint32_t ntrials,
                                       uint32_t branch_start,
                                       uint32_t nbranches,
                                       uint32_t trial_offset,
                                       uint8_t use_philox) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= nbranches * ntrials) {
        return;
    }
    const uint32_t b_rel    = tid / ntrials;
    const uint32_t branch   = branch_start + b_rel;
    const uint32_t trial_id = tid % ntrials;
    const float scale       = (branch == 1U) ? bias_snr : 0.0F;
    const float sd          = __fsqrt_rn(var_init);

    TrialNoiseStream rng;
    rng.init_seq(seed, 0U, 0U, branch, trial_id + trial_offset, normal_lut, sd,
                 use_philox != 0U);
    auto* out4 = reinterpret_cast<float4*>(
        out_folds + (static_cast<uint64_t>(tid) * nbins_padded));
    const auto* prof4        = reinterpret_cast<const float4*>(profile);
    const uint32_t vec_count = nbins_padded / 4U;
    for (uint32_t j = 0; j < vec_count; ++j) {
        const float4 noise = rng.next4();
        const float4 prof  = prof4[j];
        out4[j]            = make_float4(fmaf(prof.x, scale, noise.x),
                                         fmaf(prof.y, scale, noise.y),
                                         fmaf(prof.z, scale, noise.z),
                                         fmaf(prof.w, scale, noise.w));
    }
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
        src_folds + (static_cast<uint64_t>((branch * ntrials) + src_slot) *
                     nbins_padded));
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
                                         uint32_t nbranches,
                                         bool keep_empty_argmax) {
    const uint32_t nsurv0 = n_sel[0];
    if (threadIdx.x == 0U) {
        n_out[0] = nsurv0;
        if (nbranches > 1U) {
            n_out[1] = n_sel[1];
        }
    }
    if (!keep_empty_argmax || nsurv0 != 0U) {
        return;
    }
    // Empty-H0 genealogy floor: retain argmax in slot 0.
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
        cur_in[j] =
            cur_out[(static_cast<uint64_t>(winner) * nbins_padded) + j];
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
    const float sc     = scores[t];
    const uint8_t pass = static_cast<uint8_t>((sc > th0 ? 1U : 0U) |
                                              (sc > th1 ? 2U : 0U));
    stage_alive[t]     = static_cast<uint8_t>(alive_in[src] & pass);
    stage_root[t]      = root_in[src];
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

__global__ void compact_active_trials_kernel(const uint32_t* __restrict__ sel,
                                             const uint32_t* __restrict__ n_sel,
                                             const uint32_t* __restrict__ in_tr,
                                             uint32_t* __restrict__ out_slot,
                                             uint32_t* __restrict__ out_tr) {
    const uint32_t k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n_sel[0]) {
        return;
    }
    const uint32_t pos = sel[k];
    out_slot[k]        = pos;
    out_tr[k]          = in_tr[pos];
}

__global__ void score_profiles_batch_kernel(const float* __restrict__ folds,
                                            float* __restrict__ scores,
                                            const BoxWidth* __restrict__ widths,
                                            const float2* __restrict__ priors,
                                            uint32_t nprofiles,
                                            uint32_t nbins,
                                            uint32_t nwidths,
                                            uint32_t wlse_nwidths,
                                            float inv_stdnoise,
                                            float wlse_tau,
                                            bool use_wlse,
                                            bool sfu_exp) {
    const uint32_t p = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (p >= nprofiles) {
        return;
    }
    float prefix[1024];
    const float* row = folds + (static_cast<uint64_t>(p) * nbins);
    float acc        = 0.0F;
    for (uint32_t i = 0; i < nbins; ++i) {
        acc       = (i == 0U) ? row[i] : __fadd_rn(acc, row[i]);
        prefix[i] = acc;
    }
    if (!use_wlse) {
        scores[p] = max_boxcar_snr_from_prefix(prefix, nbins, widths, nwidths,
                                               inv_stdnoise);
    } else if (sfu_exp) {
        scores[p] = wlse_boxcar_snr_from_prefix<true>(
            prefix, nbins, widths, priors, nwidths, inv_stdnoise, wlse_tau,
            wlse_nwidths);
    } else {
        scores[p] = wlse_boxcar_snr_from_prefix<false>(
            prefix, nbins, widths, priors, nwidths, inv_stdnoise, wlse_tau,
            wlse_nwidths);
    }
}

class DeviceSignalBank final : public SignalBank {
public:
    DeviceSignalBank(thrust::device_vector<float> scores_d,
                     SizeType nstages,
                     SizeType ntrials,
                     int device_id)
        : m_scores_d(std::move(scores_d)),
          m_nstages(nstages),
          m_n(ntrials),
          m_device_id(device_id) {}

    ~DeviceSignalBank() override {
        free_on_device(m_device_id, [&] {
            m_scores_d.clear();
            m_scores_d.shrink_to_fit();
        });
    }

    SizeType size() const override { return m_n; }

    std::vector<float>
    margins(std::span<const float> thresholds) const override {
        if (thresholds.size() != m_nstages) {
            throw std::invalid_argument(
                "DeviceSignalBank::margins: length mismatch");
        }
        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        thrust::device_vector<float> thr_d(thresholds.begin(),
                                           thresholds.end());
        thrust::device_vector<float> mar_d(m_n);
        constexpr uint32_t kBlock = 256;
        const dim3 grid((static_cast<uint32_t>(m_n) + kBlock - 1U) / kBlock);
        bank_margins_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(m_scores_d.data()),
            thrust::raw_pointer_cast(thr_d.data()),
            thrust::raw_pointer_cast(mar_d.data()),
            static_cast<uint32_t>(m_nstages), static_cast<uint32_t>(m_n));
        check_last_cuda_error("bank_margins_kernel");
        std::vector<float> out(m_n);
        check_cuda(cudaMemcpyAsync(out.data(),
                                   thrust::raw_pointer_cast(mar_d.data()),
                                   m_n * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        return out;
    }

    std::vector<float>
    survivor_minima(std::span<const float> thresholds) const override {
        if (thresholds.size() != m_nstages) {
            throw std::invalid_argument(
                "DeviceSignalBank::survivor_minima: length mismatch");
        }
        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        thrust::device_vector<float> thr_d(thresholds.begin(),
                                           thresholds.end());
        thrust::device_vector<float> mar_d(m_n);
        thrust::device_vector<float> min_d(m_nstages);
        constexpr uint32_t kBlock = 256;
        const dim3 grid((static_cast<uint32_t>(m_n) + kBlock - 1U) / kBlock);
        bank_margins_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(m_scores_d.data()),
            thrust::raw_pointer_cast(thr_d.data()),
            thrust::raw_pointer_cast(mar_d.data()),
            static_cast<uint32_t>(m_nstages), static_cast<uint32_t>(m_n));
        check_last_cuda_error("bank_margins_kernel");
        bank_survivor_minima_kernel<<<static_cast<uint32_t>(m_nstages), kBlock,
                                      0, stream>>>(
            thrust::raw_pointer_cast(m_scores_d.data()),
            thrust::raw_pointer_cast(mar_d.data()),
            thrust::raw_pointer_cast(min_d.data()),
            static_cast<uint32_t>(m_nstages), static_cast<uint32_t>(m_n));
        check_last_cuda_error("bank_survivor_minima_kernel");
        std::vector<float> out(m_nstages);
        check_cuda(cudaMemcpyAsync(out.data(),
                                   thrust::raw_pointer_cast(min_d.data()),
                                   m_nstages * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        return out;
    }

private:
    thrust::device_vector<float> m_scores_d;
    SizeType m_nstages;
    SizeType m_n;
    int m_device_id;
};

class CudaBankEngine final : public BankEngine {
public:
    CudaBankEngine(const ThresholdProblem& prob, const BankConfig& cfg)
        : m_prob(prob),
          m_device_id(cfg.device_id),
          m_use_philox(cfg.cuda_rng == CudaRngMode::kPhilox),
          m_nstages(prob.nstages()) {
        m_prob.validate(1);
        if (!is_pulsar_mode(m_prob.score_mode)) {
            throw std::invalid_argument(
                "CudaBankEngine: only pulsar score modes are supported on CUDA");
        }
        if (m_prob.red_noise_q > 0.0F) {
            throw std::invalid_argument(
                "CudaBankEngine: red_noise coloring is currently CPU-only");
        }

        m_nbins        = m_prob.nbins;
        m_nbins_padded = ((m_nbins + 3U) / 4U) * 4U;
        m_profile.assign(m_nbins_padded, 0.0F);
        if (!m_prob.custom_profile.empty()) {
            std::copy_n(m_prob.custom_profile.data(), m_nbins,
                        m_profile.data());
        } else {
            fill_erf_profile(std::span<float>(m_profile).first(m_nbins),
                             m_nbins, m_prob.ref_ducy);
        }
        m_widths     = generate_box_widths(m_nbins, m_prob.ducy_max, m_prob.wtsp);
        m_profile_s0 = compute_profile_s0(
            std::span<const float>(m_profile).first(m_nbins), m_widths);
        m_bias_snr = m_prob.snr_final /
                     (m_profile_s0 *
                      static_cast<float>(std::sqrt(m_nstages + 1)));

        const auto plan = build_canonical_widths(m_widths, m_nbins);
        m_wmax          = plan.max_k;
        std::vector<BoxWidth> box_h;
        // RegScorer<NB, WMAX> iterates w = 1..WMAX (WMAX up to 64), so always
        // pad box_by_len to at least 65 entries with zeroed sentinel slots.
        std::vector<BoxWidth> box_by_len_h(
            std::max<SizeType>(m_wmax + 1U, SizeType{65}));
        std::vector<float2> wlse_h;
        if (is_wlse_mode(m_prob.score_mode)) {
            m_wlse_priors = compute_wlse_priors(
                m_nbins, m_widths, m_prob.score_mode, m_prob.wlse_priors);
        }
        for (const auto& e : plan.entries) {
            const float h =
                std::sqrt(static_cast<float>(m_nbins - e.k) /
                          static_cast<float>(m_nbins * e.k));
            const float b = static_cast<float>(e.k) * h /
                            static_cast<float>(m_nbins - e.k);
            BoxWidth bw{
                .w     = e.k,
                .hb    = h + b,
                .b     = b,
                .flags = e.flags,
            };
            box_h.push_back(bw);
            box_by_len_h[e.k] = bw;
            if (is_wlse_mode(m_prob.score_mode)) {
                const float pi_p =
                    ((e.flags & kCanonNeedPos) != 0U && e.pos_iw >= 0)
                        ? m_wlse_priors[static_cast<SizeType>(e.pos_iw)]
                        : 0.0F;
                const float pi_n =
                    ((e.flags & kCanonNeedNeg) != 0U && e.neg_iw >= 0)
                        ? m_wlse_priors[static_cast<SizeType>(e.neg_iw)]
                        : 0.0F;
                wlse_h.push_back(make_float2(pi_p, pi_n));
            }
        }

        CudaSetDeviceGuard guard(m_device_id);
        m_profile_d    = m_profile;
        m_widths_d     = box_h;
        m_box_by_len_d = box_by_len_h;
        if (!wlse_h.empty()) {
            m_wlse_priors_d = wlse_h;
        }
        const auto lut = rng::NormalSampler::lut();
        m_normal_lut_d.assign(lut.begin(), lut.end());
    }

    ~CudaBankEngine() override {
        free_on_device(m_device_id, [&] {
            m_profile_d.clear();
            m_widths_d.clear();
            m_box_by_len_d.clear();
            m_wlse_priors_d.clear();
            m_normal_lut_d.clear();
        });
    }

    Exec exec() const noexcept override { return Exec::kCuda; }
    const ThresholdProblem& problem() const noexcept override { return m_prob; }
    SizeType nstages() const noexcept override { return m_nstages; }
    SizeType nbins() const noexcept override { return m_nbins; }
    float bias_snr() const noexcept override { return m_bias_snr; }
    float profile_s0() const noexcept override { return m_profile_s0; }
    std::span<const float> profile() const noexcept override {
        return std::span<const float>(m_profile).first(m_nbins);
    }
    std::span<const SizeType> widths() const noexcept override {
        return m_widths;
    }
    std::span<const float> wlse_priors() const noexcept override {
        return m_wlse_priors;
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

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        auto dev = simulate_h1_device(m_profile_d, m_bias_snr, ntrials, seed);
        CudaSetDeviceGuard guard(m_device_id);
        std::vector<float> out(m_nstages * ntrials);
        check_cuda(cudaMemcpy(out.data(), thrust::raw_pointer_cast(dev.data()),
                              out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy H1 scores failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    std::unique_ptr<SignalBank> make_signal_bank(SizeType ntrials,
                                                 uint64_t seed) const override {
        auto dev = simulate_h1_device(m_profile_d, m_bias_snr, ntrials, seed);
        return std::make_unique<DeviceSignalBank>(std::move(dev), m_nstages,
                                                  ntrials, m_device_id);
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::h1_margins_above");
        return h1_pruned_impl(m_profile_d, m_bias_snr, thresholds, min_margin,
                              ntrials, seed);
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const override {
        const auto m = h1_margins_above(thresholds, 0.0F, ntrials, seed);
        SizeType cnt = 0;
        for (const float v : m) {
            cnt += (v > 0.0F) ? 1 : 0;
        }
        return cnt;
    }

    SizeType count_h1_survivors_for_profile(
        std::span<const float> thresholds,
        std::span<const float> custom_profile,
        float target_snr,
        SizeType ntrials,
        uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::count_h1_survivors_for_profile");
        if (custom_profile.size() != m_nbins) {
            throw std::invalid_argument("profile length != nbins");
        }
        std::vector<float> prof_pad(m_nbins_padded, 0.0F);
        std::copy_n(custom_profile.data(), m_nbins, prof_pad.data());
        const float s0   = compute_profile_s0(custom_profile, m_widths);
        const float bias = target_snr /
                           (s0 * static_cast<float>(std::sqrt(m_nstages + 1)));
        CudaSetDeviceGuard guard(m_device_id);
        thrust::device_vector<float> prof_d(prof_pad.begin(), prof_pad.end());
        const auto m =
            h1_pruned_impl(prof_d, bias, thresholds, 0.0F, ntrials, seed);
        SizeType cnt = 0;
        for (const float v : m) {
            cnt += (v > 0.0F) ? 1 : 0;
        }
        return cnt;
    }

    std::vector<float>
    simulate_h1_scores_for_profile(std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const override {
        if (custom_profile.size() != m_nbins) {
            throw std::invalid_argument("profile length != nbins");
        }
        std::vector<float> prof_pad(m_nbins_padded, 0.0F);
        std::copy_n(custom_profile.data(), m_nbins, prof_pad.data());
        const float s0   = compute_profile_s0(custom_profile, m_widths);
        const float bias = target_snr /
                           (s0 * static_cast<float>(std::sqrt(m_nstages + 1)));
        CudaSetDeviceGuard guard(m_device_id);
        thrust::device_vector<float> prof_d(prof_pad.begin(), prof_pad.end());
        auto dev = simulate_h1_device(prof_d, bias, ntrials, seed);
        std::vector<float> out(m_nstages * ntrials);
        check_cuda(cudaMemcpy(out.data(), thrust::raw_pointer_cast(dev.data()),
                              out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy H1 scores failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    std::vector<StageState>
    evaluate_schedule(std::span<const float> thresholds,
                      SizeType ntrials,
                      uint64_t seed,
                      bool h0_only) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CudaBankEngine::evaluate_schedule");
        const auto ntrials_u     = static_cast<uint32_t>(ntrials);
        const auto padded        = static_cast<uint32_t>(m_nbins_padded);
        const uint32_t nbranches = h0_only ? 1U : 2U;
        const SizeType rows      = nbranches * ntrials * m_nbins_padded;

        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> scores(nbranches * ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(nbranches * ntrials);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        thrust::device_vector<uint32_t> counts(2 * (m_nstages + 1), ntrials_u);

        size_t temp_bytes = 0;
        check_cuda(cub::DeviceSelect::If(
                       nullptr, temp_bytes,
                       thrust::counting_iterator<uint32_t>(0),
                       thrust::raw_pointer_cast(idx.data()),
                       thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                       AboveThreshold{thrust::raw_pointer_cast(scores.data()),
                                      0.0F},
                       stream),
                   "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);
        record_vram((2 * rows + nbranches * ntrials) * sizeof(float) +
                    temp_bytes);

        constexpr uint32_t kBlock = 256;
        const dim3 grid(((nbranches * ntrials_u) + kBlock - 1U) / kBlock);
        init_folds_eval_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(buf_a.data()),
            thrust::raw_pointer_cast(m_profile_d.data()),
            thrust::raw_pointer_cast(m_normal_lut_d.data()), padded, m_bias_snr,
            1.0F, seed, ntrials_u, 0U, nbranches, 0U,
            m_use_philox ? 1U : 0U);
        check_last_cuda_error("init_folds_eval_kernel");

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = make_params(m_profile_d, m_bias_snr, var_in,
                                                1.0F, istage, seed);
            uint32_t* n_in =
                thrust::raw_pointer_cast(counts.data()) + (2 * istage);
            uint32_t* n_out =
                thrust::raw_pointer_cast(counts.data()) + (2 * (istage + 1));
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream,
                    thrust::raw_pointer_cast(buf_a.data()), n_in,
                    thrust::raw_pointer_cast(buf_b.data()),
                    thrust::raw_pointer_cast(scores.data()), params, ntrials_u,
                    static_cast<uint32_t>(istage), 0U, 0U,
                    nbranches * ntrials_u);
            });
            check_last_cuda_error("evaluate_stage");
            for (uint32_t b = 0; b < nbranches; ++b) {
                check_cuda(
                    cub::DeviceSelect::If(
                        thrust::raw_pointer_cast(temp.data()), temp_bytes,
                        thrust::counting_iterator<uint32_t>(0),
                        thrust::raw_pointer_cast(idx.data()) + (b * ntrials_u),
                        thrust::raw_pointer_cast(n_sel.data()) + b, ntrials_u,
                        AboveThreshold{thrust::raw_pointer_cast(scores.data()) +
                                           (b * ntrials_u),
                                       thresholds[istage]},
                        stream),
                    "cub::DeviceSelect::If failed");
            }
            gather_folds_kernel<<<grid, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_b.data()),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()),
                thrust::raw_pointer_cast(buf_a.data()), ntrials_u, padded,
                nbranches);
            check_last_cuda_error("gather_folds_kernel");
            evaluate_finalize_kernel<kBlock><<<1, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_b.data()),
                thrust::raw_pointer_cast(scores.data()),
                thrust::raw_pointer_cast(n_sel.data()),
                thrust::raw_pointer_cast(buf_a.data()), n_out, ntrials_u,
                padded, nbranches, /*keep_empty_argmax=*/false);
            check_last_cuda_error("evaluate_finalize_kernel");
            var_in += 1.0F;
        }

        std::vector<uint32_t> counts_h(counts.size());
        check_cuda(cudaMemcpyAsync(counts_h.data(),
                                   thrust::raw_pointer_cast(counts.data()),
                                   counts_h.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync counts failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);

        std::vector<StageState> states(m_nstages);
        StageState prev       = StageState::initial();
        const float ntrials_f = static_cast<float>(ntrials);
        for (SizeType s = 0; s < m_nstages; ++s) {
            const uint32_t c0 = counts_h[2 * (s + 1)];
            const uint32_t c1 = h0_only ? ntrials_u : counts_h[2 * (s + 1) + 1];
            StageState cur    = prev.gen_next(
                thresholds[s], static_cast<float>(c0) / ntrials_f,
                static_cast<float>(c1) / ntrials_f,
                m_prob.branching_pattern[s]);
            states[s] = cur;
            prev      = cur;
            if (!h0_only && c1 == 0U) {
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
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = ntrials * m_nbins_padded;

        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> scores(m_nstages * ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> parent(m_nstages * ntrials, 0U);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        thrust::device_vector<uint32_t> counts(2 * (m_nstages + 1), ntrials_u);

        size_t temp_bytes = 0;
        check_cuda(cub::DeviceSelect::If(
                       nullptr, temp_bytes,
                       thrust::counting_iterator<uint32_t>(0),
                       thrust::raw_pointer_cast(idx.data()),
                       thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                       AboveThreshold{thrust::raw_pointer_cast(scores.data()),
                                      0.0F},
                       stream),
                   "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);
        record_vram((2 * rows + m_nstages * ntrials) * sizeof(float) +
                    (m_nstages * ntrials) * sizeof(uint32_t) + temp_bytes);

        constexpr uint32_t kBlock = 256;
        const dim3 grid((ntrials_u + kBlock - 1U) / kBlock);
        init_folds_eval_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(buf_a.data()),
            thrust::raw_pointer_cast(m_profile_d.data()),
            thrust::raw_pointer_cast(m_normal_lut_d.data()), padded, m_bias_snr,
            1.0F, seed, ntrials_u, 0U, 1U, 0U, m_use_philox ? 1U : 0U);
        check_last_cuda_error("init_folds_eval_kernel");

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = make_params(m_profile_d, m_bias_snr, var_in,
                                                1.0F, istage, seed);
            uint32_t* n_in =
                thrust::raw_pointer_cast(counts.data()) + (2 * istage);
            uint32_t* n_out =
                thrust::raw_pointer_cast(counts.data()) + (2 * (istage + 1));
            float* stage_scores =
                thrust::raw_pointer_cast(scores.data()) + (istage * ntrials);
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream,
                    thrust::raw_pointer_cast(buf_a.data()), n_in,
                    thrust::raw_pointer_cast(buf_b.data()), stage_scores,
                    params, ntrials_u, static_cast<uint32_t>(istage), 0U, 0U,
                    ntrials_u);
            });
            check_last_cuda_error("evaluate_stage");
            check_cuda(
                cub::DeviceSelect::If(
                    thrust::raw_pointer_cast(temp.data()), temp_bytes,
                    thrust::counting_iterator<uint32_t>(0),
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                    AboveThreshold{stage_scores, thresholds[istage]}, stream),
                "cub::DeviceSelect::If failed");
            if (istage + 1 < m_nstages) {
                genealogy_parent_kernel<<<grid, kBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()),
                    thrust::raw_pointer_cast(parent.data()) +
                        (istage * ntrials),
                    seed, static_cast<uint32_t>(istage + 1), ntrials_u,
                    m_use_philox ? 1U : 0U);
                check_last_cuda_error("genealogy_parent_kernel");
            }
            gather_folds_kernel<<<grid, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_b.data()),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()),
                thrust::raw_pointer_cast(buf_a.data()), ntrials_u, padded, 1U);
            check_last_cuda_error("gather_folds_kernel");
            evaluate_finalize_kernel<kBlock><<<1, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_b.data()), stage_scores,
                thrust::raw_pointer_cast(n_sel.data()),
                thrust::raw_pointer_cast(buf_a.data()), n_out, ntrials_u,
                padded, 1U, /*keep_empty_argmax=*/true);
            check_last_cuda_error("evaluate_finalize_kernel");
            var_in += 1.0F;
        }

        NoiseGenealogy out;
        out.ntrials = ntrials;
        out.scores.resize(m_nstages * ntrials);
        out.parent.resize(m_nstages * ntrials);
        out.pass_rate.resize(m_nstages);
        std::vector<uint32_t> counts_h(counts.size());

        check_cuda(cudaMemcpyAsync(out.scores.data(),
                                   thrust::raw_pointer_cast(scores.data()),
                                   out.scores.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync scores failed");
        check_cuda(cudaMemcpyAsync(out.parent.data(),
                                   thrust::raw_pointer_cast(parent.data()),
                                   out.parent.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync parent failed");
        check_cuda(cudaMemcpyAsync(counts_h.data(),
                                   thrust::raw_pointer_cast(counts.data()),
                                   counts_h.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync counts failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);

        for (SizeType s = 0; s < m_nstages; ++s) {
            out.pass_rate[s] = static_cast<double>(counts_h[2 * (s + 1)]) /
                               static_cast<double>(ntrials);
            uint32_t* row = out.parent.data() + (s * ntrials);
            if (s + 1 < m_nstages && row[0] == kInvalidIndex) {
                const float* sc = out.scores.data() + (s * ntrials);
                const auto best = static_cast<uint32_t>(
                    std::max_element(sc, sc + ntrials) - sc);
                std::fill_n(row, ntrials, best);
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
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = ntrials * m_nbins_padded;

        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> stage_scores(ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        thrust::device_vector<uint32_t> n_in(2, ntrials_u);
        thrust::device_vector<uint8_t> alive_in(ntrials, 3U);
        thrust::device_vector<uint32_t> root_in(ntrials, 0U);
        thrust::device_vector<uint8_t> all_alive(m_nstages * ntrials, 0U);
        thrust::device_vector<uint32_t> all_root(m_nstages * ntrials, 0U);

        size_t temp_bytes = 0;
        check_cuda(
            cub::DeviceSelect::If(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                NonZeroByte{thrust::raw_pointer_cast(all_alive.data())}, stream),
            "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);
        record_vram((2 * rows + ntrials) * sizeof(float) +
                    m_nstages * ntrials * (1 + sizeof(uint32_t)) + temp_bytes);

        constexpr uint32_t kBlock = 256;
        const dim3 grid((ntrials_u + kBlock - 1U) / kBlock);
        init_folds_eval_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(buf_a.data()),
            thrust::raw_pointer_cast(m_profile_d.data()),
            thrust::raw_pointer_cast(m_normal_lut_d.data()), padded, m_bias_snr,
            1.0F, seed, ntrials_u, 0U, 1U, 0U, m_use_philox ? 1U : 0U);
        check_last_cuda_error("init_folds_eval_kernel");
        union_audit_init_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(alive_in.data()),
            thrust::raw_pointer_cast(root_in.data()), ntrials_u);
        check_last_cuda_error("union_audit_init_kernel");

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = make_params(m_profile_d, m_bias_snr, var_in,
                                                1.0F, istage, seed);
            const auto stage_u = static_cast<uint32_t>(istage);
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream,
                    thrust::raw_pointer_cast(buf_a.data()),
                    thrust::raw_pointer_cast(n_in.data()),
                    thrust::raw_pointer_cast(buf_b.data()),
                    thrust::raw_pointer_cast(stage_scores.data()), params,
                    ntrials_u, stage_u, 0U, 0U, ntrials_u);
            });
            check_last_cuda_error("evaluate_stage");

            uint8_t* stage_alive =
                thrust::raw_pointer_cast(all_alive.data()) + (istage * ntrials);
            uint32_t* stage_root =
                thrust::raw_pointer_cast(all_root.data()) + (istage * ntrials);
            union_audit_mark_kernel<<<grid, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(stage_scores.data()),
                thrust::raw_pointer_cast(alive_in.data()),
                thrust::raw_pointer_cast(root_in.data()),
                thrust::raw_pointer_cast(n_in.data()), stage_alive, stage_root,
                base[istage], trial[istage], seed, stage_u, ntrials_u,
                m_use_philox ? 1U : 0U);
            check_last_cuda_error("union_audit_mark_kernel");

            if (istage + 1 < m_nstages) {
                check_cuda(
                    cub::DeviceSelect::If(
                        thrust::raw_pointer_cast(temp.data()), temp_bytes,
                        thrust::counting_iterator<uint32_t>(0),
                        thrust::raw_pointer_cast(idx.data()),
                        thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                        NonZeroByte{stage_alive}, stream),
                    "cub::DeviceSelect::If failed");
                gather_folds_kernel<<<grid, kBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(buf_b.data()),
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()),
                    thrust::raw_pointer_cast(buf_a.data()), ntrials_u, padded,
                    1U);
                check_last_cuda_error("gather_folds_kernel");
                union_audit_compact_meta_kernel<<<grid, kBlock, 0, stream>>>(
                    stage_alive, stage_root,
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()),
                    thrust::raw_pointer_cast(alive_in.data()),
                    thrust::raw_pointer_cast(root_in.data()),
                    thrust::raw_pointer_cast(n_in.data()), ntrials_u);
                check_last_cuda_error("union_audit_compact_meta_kernel");
            }
            var_in += 1.0F;
        }

        std::vector<uint8_t> all_alive_h(m_nstages * ntrials);
        std::vector<uint32_t> all_root_h(m_nstages * ntrials);
        check_cuda(cudaMemcpyAsync(all_alive_h.data(),
                                   thrust::raw_pointer_cast(all_alive.data()),
                                   all_alive_h.size(), cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync all_alive failed");
        check_cuda(cudaMemcpyAsync(all_root_h.data(),
                                   thrust::raw_pointer_cast(all_root.data()),
                                   all_root_h.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync all_root failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);

        for (SizeType s = 0; s < m_nstages; ++s) {
            const SizeType k = acc.add_stage(
                s,
                std::span<const uint8_t>(all_alive_h.data() + (s * ntrials),
                                         ntrials),
                std::span<const uint32_t>(all_root_h.data() + (s * ntrials),
                                          ntrials));
            if (k == 0) {
                break;
            }
        }
        return acc.finish();
    }

private:
    void record_vram(uint64_t bytes) const noexcept {
        uint64_t cur = m_peak_vram.load(std::memory_order_relaxed);
        while (bytes > cur &&
               !m_peak_vram.compare_exchange_weak(cur, bytes,
                                                  std::memory_order_relaxed)) {
        }
    }

    template <typename F> void with_scorer(F&& f) const {
        dispatch_scorer(m_nbins, m_nbins_padded, m_wmax,
                        is_wlse_mode(m_prob.score_mode), m_prob.wlse_sfu_exp,
                        std::forward<F>(f));
    }

    TrialSimParams make_params(const thrust::device_vector<float>& prof_d,
                               float bias,
                               float var_in,
                               float var_add,
                               SizeType istage,
                               uint64_t seed) const {
        TrialSimParams p;
        p.profile      = thrust::raw_pointer_cast(prof_d.data());
        p.normal_lut   = thrust::raw_pointer_cast(m_normal_lut_d.data());
        p.widths       = thrust::raw_pointer_cast(m_widths_d.data());
        p.box_by_len   = thrust::raw_pointer_cast(m_box_by_len_d.data());
        p.wlse_priors  = m_wlse_priors_d.empty()
                             ? nullptr
                             : thrust::raw_pointer_cast(m_wlse_priors_d.data());
        p.nbins        = static_cast<uint32_t>(m_nbins);
        p.nbins_padded = static_cast<uint32_t>(m_nbins_padded);
        p.nwidths      = static_cast<uint32_t>(m_widths_d.size());
        p.wlse_nwidths = static_cast<uint32_t>(m_widths.size());
        p.bias_snr     = bias;
        p.var_in       = var_in;
        p.var_add      = var_add;
        p.wlse_tau     = is_wlse_mode(m_prob.score_mode)
                             ? wlse_stage_tau(m_prob.snr_final, istage,
                                              m_nstages, m_prob.wlse_tau_scale)
                             : 1.0F;
        p.seed         = seed;
        p.use_philox   = m_use_philox ? 1U : 0U;
        return p;
    }

    thrust::device_vector<float>
    simulate_h1_device(const thrust::device_vector<float>& prof_d,
                       float bias,
                       SizeType ntrials,
                       uint64_t seed) const {
        if (ntrials < 1 || ntrials > (SizeType{1} << 20U)) {
            throw std::invalid_argument(
                "CudaBankEngine::simulate_h1_scores: ntrials out of range");
        }
        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        const auto padded = static_cast<uint32_t>(m_nbins_padded);
        const SizeType chunk =
            std::min<SizeType>(ntrials, SizeType{1} << 16U);

        thrust::device_vector<float> all_scores(m_nstages * ntrials, 0.0F);
        thrust::device_vector<float> buf_a(chunk * m_nbins_padded, 0.0F);
        thrust::device_vector<float> buf_b(chunk * m_nbins_padded, 0.0F);
        thrust::device_vector<uint32_t> n_in(2, static_cast<uint32_t>(chunk));
        record_vram((m_nstages * ntrials + 2 * chunk * m_nbins_padded) *
                    sizeof(float));

        constexpr uint32_t kBlock = 256;
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const auto n_c = static_cast<uint32_t>(
                std::min(chunk, ntrials - offset));
            n_in[1] = n_c;
            const dim3 grid((n_c + kBlock - 1U) / kBlock);
            init_folds_eval_kernel<<<grid, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_a.data()),
                thrust::raw_pointer_cast(prof_d.data()),
                thrust::raw_pointer_cast(m_normal_lut_d.data()), padded, bias,
                1.0F, seed, n_c, 1U, 1U, static_cast<uint32_t>(offset),
                m_use_philox ? 1U : 0U);
            check_last_cuda_error("init_folds_eval_kernel");

            float* cur_in  = thrust::raw_pointer_cast(buf_a.data());
            float* cur_out = thrust::raw_pointer_cast(buf_b.data());
            float var_in   = 1.0F;
            for (SizeType istage = 0; istage < m_nstages; ++istage) {
                TrialSimParams params =
                    make_params(prof_d, bias, var_in, 1.0F, istage, seed);
                float* stage_scores =
                    thrust::raw_pointer_cast(all_scores.data()) +
                    (istage * ntrials) + offset;
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::evaluate_stage(
                        grid, kBlock, stream, cur_in,
                        thrust::raw_pointer_cast(n_in.data()), cur_out,
                        stage_scores, params, n_c,
                        static_cast<uint32_t>(istage), n_c,
                        static_cast<uint32_t>(offset), 2U * n_c, n_c);
                });
                check_last_cuda_error("evaluate_stage H1");
                std::swap(cur_in, cur_out);
                var_in += 1.0F;
            }
        }
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);
        return all_scores;
    }

    std::vector<float>
    h1_pruned_impl(const thrust::device_vector<float>& prof_d,
                   float bias,
                   std::span<const float> thresholds,
                   float min_margin,
                   SizeType ntrials,
                   uint64_t seed) const {
        CudaSetDeviceGuard guard(m_device_id);
        CudaStream stream;
        const auto padded = static_cast<uint32_t>(m_nbins_padded);
        const SizeType chunk =
            std::min<SizeType>(ntrials, SizeType{1} << 16U);

        thrust::device_vector<float> margins_d(ntrials, FLT_MAX);
        thrust::device_vector<float> buf_a(chunk * m_nbins_padded, 0.0F);
        thrust::device_vector<float> buf_b(chunk * m_nbins_padded, 0.0F);
        thrust::device_vector<uint32_t> active_tr_a(chunk);
        thrust::device_vector<uint32_t> active_tr_b(chunk);
        thrust::device_vector<uint32_t> active_slot(chunk);
        thrust::device_vector<uint32_t> sel_pos(chunk);
        thrust::device_vector<uint8_t> keep_d(chunk);
        thrust::device_vector<uint32_t> n_sel(1, 0U);

        size_t temp_bytes = 0;
        check_cuda(
            cub::DeviceSelect::If(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(sel_pos.data()),
                thrust::raw_pointer_cast(n_sel.data()),
                static_cast<uint32_t>(chunk),
                NonZeroByte{thrust::raw_pointer_cast(keep_d.data())}, stream),
            "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);
        record_vram((2 * chunk * m_nbins_padded + ntrials) * sizeof(float) +
                    temp_bytes);

        constexpr uint32_t kBlock = 256;
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            uint32_t n_act =
                static_cast<uint32_t>(std::min(chunk, ntrials - offset));
            thrust::sequence(active_tr_a.begin(), active_tr_a.begin() + n_act,
                             0U);
            const dim3 grid_init((n_act + kBlock - 1U) / kBlock);
            init_folds_eval_kernel<<<grid_init, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_a.data()),
                thrust::raw_pointer_cast(prof_d.data()),
                thrust::raw_pointer_cast(m_normal_lut_d.data()), padded, bias,
                1.0F, seed, n_act, 1U, 1U, static_cast<uint32_t>(offset),
                m_use_philox ? 1U : 0U);
            check_last_cuda_error("init_folds_eval_kernel");

            float* cur_in         = thrust::raw_pointer_cast(buf_a.data());
            float* cur_out        = thrust::raw_pointer_cast(buf_b.data());
            uint32_t* tr_in       = thrust::raw_pointer_cast(active_tr_a.data());
            uint32_t* tr_out      = thrust::raw_pointer_cast(active_tr_b.data());
            const uint32_t* slots = nullptr;
            float var_in          = 1.0F;

            for (SizeType istage = 0; istage < m_nstages && n_act > 0U;
                 ++istage) {
                TrialSimParams params =
                    make_params(prof_d, bias, var_in, 1.0F, istage, seed);
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::h1_pruned_stage(
                        stream, cur_in, cur_out, slots, tr_in,
                        thrust::raw_pointer_cast(margins_d.data()),
                        thrust::raw_pointer_cast(keep_d.data()), params, n_act,
                        static_cast<uint32_t>(istage),
                        static_cast<uint32_t>(offset), thresholds[istage],
                        min_margin);
                });
                check_last_cuda_error("h1_pruned_stage");

                if (istage + 1 < m_nstages) {
                    check_cuda(
                        cub::DeviceSelect::If(
                            thrust::raw_pointer_cast(temp.data()), temp_bytes,
                            thrust::counting_iterator<uint32_t>(0),
                            thrust::raw_pointer_cast(sel_pos.data()),
                            thrust::raw_pointer_cast(n_sel.data()), n_act,
                            NonZeroByte{thrust::raw_pointer_cast(keep_d.data())},
                            stream),
                        "cub::DeviceSelect::If failed");
                    const dim3 g_comp((n_act + kBlock - 1U) / kBlock);
                    compact_active_trials_kernel<<<g_comp, kBlock, 0, stream>>>(
                        thrust::raw_pointer_cast(sel_pos.data()),
                        thrust::raw_pointer_cast(n_sel.data()), tr_in,
                        thrust::raw_pointer_cast(active_slot.data()), tr_out);
                    check_last_cuda_error("compact_active_trials_kernel");
                    // Sync compacted survivor count so the next launch covers
                    // exactly the surviving trials without stale slots.
                    check_cuda(
                        cudaMemcpyAsync(&n_act,
                                        thrust::raw_pointer_cast(n_sel.data()),
                                        sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync n_act failed");
                    check_cuda(cudaStreamSynchronize(stream),
                               "cudaStreamSynchronize failed");
                    m_syncs.fetch_add(1, std::memory_order_relaxed);
                    std::swap(cur_in, cur_out);
                    std::swap(tr_in, tr_out);
                    slots = thrust::raw_pointer_cast(active_slot.data());
                }
                var_in += 1.0F;
            }
        }

        std::vector<float> out(ntrials);
        check_cuda(cudaMemcpyAsync(out.data(),
                                   thrust::raw_pointer_cast(margins_d.data()),
                                   ntrials * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync margins failed");
        check_cuda(cudaStreamSynchronize(stream),
                   "cudaStreamSynchronize failed");
        m_syncs.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    ThresholdProblem m_prob;
    int m_device_id{0};
    bool m_use_philox{false};
    SizeType m_nstages{0};
    SizeType m_nbins{0};
    SizeType m_nbins_padded{0};
    SizeType m_wmax{1};
    float m_bias_snr{0.0F};
    float m_profile_s0{1.0F};
    std::vector<float> m_profile;
    std::vector<SizeType> m_widths;
    std::vector<float> m_wlse_priors;

    thrust::device_vector<float> m_profile_d;
    thrust::device_vector<BoxWidth> m_widths_d;
    thrust::device_vector<BoxWidth> m_box_by_len_d;
    thrust::device_vector<float2> m_wlse_priors_d;
    thrust::device_vector<float> m_normal_lut_d;

    mutable std::atomic<uint64_t> m_syncs{0};
    mutable std::atomic<uint64_t> m_peak_vram{0};
};

} // namespace

} // namespace cuda

std::unique_ptr<BankEngine> make_bank_cuda(const ThresholdProblem& problem,
                                           const BankConfig& config) {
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
    const auto plan = build_canonical_widths(widths, nbins);
    std::vector<cuda::BoxWidth> bw_h;
    std::vector<float2> pr_h;
    std::vector<float> priors;
    if (is_wlse_mode(mode)) {
        priors = compute_wlse_priors(nbins, widths, mode, wlse_priors);
    }
    for (const auto& e : plan.entries) {
        const float h = std::sqrt(static_cast<float>(nbins - e.k) /
                                  static_cast<float>(nbins * e.k));
        const float b =
            static_cast<float>(e.k) * h / static_cast<float>(nbins - e.k);
        bw_h.push_back(
            cuda::BoxWidth{.w = e.k, .hb = h + b, .b = b, .flags = e.flags});
        if (is_wlse_mode(mode)) {
            const float pp =
                ((e.flags & kCanonNeedPos) != 0U && e.pos_iw >= 0)
                    ? priors[static_cast<SizeType>(e.pos_iw)]
                    : 0.0F;
            const float pn =
                ((e.flags & kCanonNeedNeg) != 0U && e.neg_iw >= 0)
                    ? priors[static_cast<SizeType>(e.neg_iw)]
                    : 0.0F;
            pr_h.push_back(make_float2(pp, pn));
        }
    }

    cuda::CudaSetDeviceGuard guard(device_id);
    cuda::CudaStream stream;
    thrust::device_vector<float> folds_d(folds.begin(), folds.end());
    thrust::device_vector<float> scores_d(nprofiles, 0.0F);
    thrust::device_vector<cuda::BoxWidth> widths_d(bw_h.begin(), bw_h.end());
    thrust::device_vector<float2> priors_d(pr_h.begin(), pr_h.end());

    constexpr uint32_t kBlock = 256;
    const dim3 grid((static_cast<uint32_t>(nprofiles) + kBlock - 1U) / kBlock);
    cuda::score_profiles_batch_kernel<<<grid, kBlock, 0, stream>>>(
        thrust::raw_pointer_cast(folds_d.data()),
        thrust::raw_pointer_cast(scores_d.data()),
        thrust::raw_pointer_cast(widths_d.data()),
        priors_d.empty() ? nullptr : thrust::raw_pointer_cast(priors_d.data()),
        static_cast<uint32_t>(nprofiles), static_cast<uint32_t>(nbins),
        static_cast<uint32_t>(bw_h.size()),
        static_cast<uint32_t>(widths.size()), 1.0F / stdnoise, wlse_tau,
        is_wlse_mode(mode), wlse_sfu_exp);
    cuda::check_last_cuda_error("score_profiles_batch_kernel");

    std::vector<float> out(nprofiles);
    cuda::check_cuda(
        cudaMemcpyAsync(out.data(), thrust::raw_pointer_cast(scores_d.data()),
                        nprofiles * sizeof(float), cudaMemcpyDeviceToHost,
                        stream),
        "cudaMemcpyAsync failed");
    cuda::check_cuda(cudaStreamSynchronize(stream),
                     "cudaStreamSynchronize failed");
    return out;
}

} // namespace dts
