#include "dts/bank.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

/// Symmetric circulant square-root filter for red-noise coloring:
/// PSD(k) = 1 + q * min(k, N-k)^(-alpha) for k = 1..N-1, PSD(0) = 1.
struct RedNoiseColorer {
    SizeType nbins{0};
    std::vector<float> kernel; ///< circulant impulse response h[0..nbins-1]

    RedNoiseColorer() = default;
    RedNoiseColorer(SizeType n, float alpha, float q) : nbins(n) {
        if (!(q > 0.0F) || n < 4) {
            return;
        }
        kernel.assign(n, 0.0F);
        const auto nd = static_cast<double>(n);
        for (SizeType d = 0; d < n; ++d) {
            double acc = 1.0; // k = 0 DC term (PSD = 1)
            for (SizeType k = 1; k < n; ++k) {
                const SizeType fk = std::min(k, n - k);
                const double psd =
                    1.0 + (static_cast<double>(q) *
                           std::pow(static_cast<double>(fk),
                                    -static_cast<double>(alpha)));
                const double ang = 2.0 * std::numbers::pi *
                                   static_cast<double>(k * d) / nd;
                acc += std::sqrt(psd) * std::cos(ang);
            }
            kernel[d] = static_cast<float>(acc / nd);
        }
    }

    [[nodiscard]] bool active() const noexcept { return !kernel.empty(); }

    void apply(const float* __restrict__ white,
               float* __restrict__ colored) const noexcept {
        const SizeType n = nbins;
        for (SizeType j = 0; j < n; ++j) {
            float acc = 0.0F;
            for (SizeType m = 0; m < n; ++m) {
                const SizeType idx = (j >= m) ? (j - m) : (j + n - m);
                acc += kernel[idx] * white[m];
            }
            colored[j] = acc;
        }
    }
};

class CpuBankEngine final : public BankEngine {
public:
    CpuBankEngine(const ThresholdProblem& prob, const BankConfig& cfg)
        : m_prob(prob),
          m_nthreads(std::max(1, cfg.nthreads)),
          m_nstages(prob.nstages()) {
        m_prob.validate(1);
        if (is_pulsar_mode(m_prob.score_mode)) {
            m_nbins = m_prob.nbins;
            m_profile.assign(m_nbins, 0.0F);
            if (!m_prob.custom_profile.empty()) {
                std::copy_n(m_prob.custom_profile.data(), m_nbins,
                            m_profile.data());
            } else {
                fill_erf_profile(m_profile, m_nbins, m_prob.ref_ducy);
            }
            m_widths = generate_box_widths(m_nbins, m_prob.ducy_max, m_prob.wtsp);
            m_profile_s0 = compute_profile_s0(m_profile, m_widths);
            m_bias_snr   = m_prob.snr_final /
                         (m_profile_s0 *
                          static_cast<float>(std::sqrt(m_nstages + 1)));
            m_glrt_scorer = BoxcarGlrtScorer(m_nbins, m_widths);
            if (is_wlse_mode(m_prob.score_mode)) {
                m_wlse_priors = compute_wlse_priors(
                    m_nbins, m_widths, m_prob.score_mode, m_prob.wlse_priors);
                m_wlse_scorer = BoxcarWlseScorer(m_nbins, m_widths, m_wlse_priors);
            }
            if (m_prob.red_noise_q > 0.0F) {
                m_red = RedNoiseColorer(m_nbins, m_prob.red_noise_alpha,
                                        m_prob.red_noise_q);
            }
        } else if (m_prob.score_mode == ScoreMode::kGaussian1D) {
            m_nbins      = 1;
            m_profile    = {1.0F};
            m_profile_s0 = 1.0F;
            m_bias_snr   = m_prob.snr_final /
                         static_cast<float>(std::sqrt(m_nstages + 1));
        } else {
            // kCw2F: additive noncentral chi^2_4 segments.
            // Store running sum of 2F in 1 float per trial.
            // Per-segment noncentrality lambda_seg = snr_final * sqrt(8 / (M+1))
            // so standardized final score has mean snr_final and H0 variance 1.
            m_nbins      = 1;
            m_profile    = {1.0F};
            m_profile_s0 = 1.0F;
            const double lambda_seg =
                static_cast<double>(m_prob.snr_final) *
                std::sqrt(8.0 / static_cast<double>(m_nstages + 1));
            m_bias_snr = static_cast<float>(std::sqrt(lambda_seg));
        }
    }

    Exec exec() const noexcept override { return Exec::kCpu; }
    const ThresholdProblem& problem() const noexcept override { return m_prob; }
    SizeType nstages() const noexcept override { return m_nstages; }
    SizeType nbins() const noexcept override { return m_nbins; }
    float bias_snr() const noexcept override { return m_bias_snr; }
    float profile_s0() const noexcept override { return m_profile_s0; }
    std::span<const float> profile() const noexcept override { return m_profile; }
    std::span<const SizeType> widths() const noexcept override { return m_widths; }
    std::span<const float> wlse_priors() const noexcept override {
        return m_wlse_priors;
    }

    void reset_telemetry() const noexcept override {
        m_peak_ram.store(0, std::memory_order_relaxed);
    }

    Telemetry telemetry() const noexcept override {
        Telemetry t;
        t.peak_ram_bytes = m_peak_ram.load(std::memory_order_relaxed);
        return t;
    }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        return simulate_h1_impl(m_profile, m_bias_snr, ntrials, seed);
    }

    std::vector<float>
    simulate_h1_scores_for_profile(std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const override {
        if (!is_pulsar_mode(m_prob.score_mode)) {
            throw std::invalid_argument(
                "simulate_h1_scores_for_profile requires a pulsar mode");
        }
        if (custom_profile.size() != m_nbins) {
            throw std::invalid_argument(
                "simulate_h1_scores_for_profile: profile length != nbins");
        }
        const float s0   = compute_profile_s0(custom_profile, m_widths);
        const float bias = target_snr /
                           (s0 * static_cast<float>(std::sqrt(m_nstages + 1)));
        return simulate_h1_impl(custom_profile, bias, ntrials, seed);
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::h1_margins_above");
        std::vector<float> margins(ntrials, 0.0F);
        (void)run_h1_trials(m_profile, m_bias_snr, ntrials, seed, nullptr,
                            thresholds, min_margin, &margins);
        return margins;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::count_h1_survivors");
        return run_h1_trials(m_profile, m_bias_snr, ntrials, seed, nullptr,
                             thresholds, 0.0F, nullptr);
    }

    SizeType count_h1_survivors_for_profile(std::span<const float> thresholds,
                                            std::span<const float> custom_profile,
                                            float target_snr,
                                            SizeType ntrials,
                                            uint64_t seed) const override {
        if (!is_pulsar_mode(m_prob.score_mode)) {
            throw std::invalid_argument(
                "count_h1_survivors_for_profile requires a pulsar mode");
        }
        if (custom_profile.size() != m_nbins) {
            throw std::invalid_argument(
                "count_h1_survivors_for_profile: profile length != nbins");
        }
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::count_h1_survivors_for_profile");
        const float s0   = compute_profile_s0(custom_profile, m_widths);
        const float bias = target_snr /
                           (s0 * static_cast<float>(std::sqrt(m_nstages + 1)));
        return run_h1_trials(custom_profile, bias, ntrials, seed, nullptr,
                             thresholds, 0.0F, nullptr);
    }

    std::vector<StageState>
    evaluate_schedule(std::span<const float> thresholds,
                      SizeType ntrials,
                      uint64_t seed,
                      bool h0_only) const override {
        return evaluate_impl(thresholds, ntrials, seed, h0_only, nullptr);
    }

    NoiseGenealogy simulate_h0_genealogy(std::span<const float> thresholds,
                                         SizeType ntrials,
                                         uint64_t seed) const override {
        NoiseGenealogy gen;
        gen.ntrials = ntrials;
        gen.scores.assign(m_nstages * ntrials, 0.0F);
        gen.parent.assign(m_nstages * ntrials, 0U);
        gen.pass_rate.assign(m_nstages, 0.0);
        (void)evaluate_impl(thresholds, ntrials, seed, /*h0_only=*/true, &gen);
        return gen;
    }

    PairedAuditResult paired_union_audit(std::span<const float> base,
                                         std::span<const float> trial,
                                         double r,
                                         double w_terminal,
                                         SizeType ntrials,
                                         uint64_t seed) const override {
        check_schedule(base, m_nstages, ntrials,
                       "CpuBankEngine::paired_union_audit");
        check_schedule(trial, m_nstages, ntrials,
                       "CpuBankEngine::paired_union_audit");
        PairedAuditAccumulator acc(m_prob.branching_pattern, r, w_terminal,
                                   ntrials);
        const auto n_u     = static_cast<uint32_t>(ntrials);
        const SizeType nb  = m_nbins;
        const int nthreads = m_nthreads;

        std::vector<float> folds(ntrials * nb, 0.0F);
        std::vector<float> generated(ntrials * nb, 0.0F);
        std::vector<float> noise(ntrials * nb, 0.0F);
        std::vector<float> scores(ntrials, 0.0F);
        std::vector<uint8_t> alive(ntrials, 3U);
        std::vector<uint32_t> root(ntrials);
        std::iota(root.begin(), root.end(), 0U);

        std::vector<float> next_folds(ntrials * nb, 0.0F);
        std::vector<uint8_t> next_alive(ntrials, 0U);
        std::vector<uint32_t> next_root(ntrials, 0U);
        std::vector<uint32_t> surv_idx(ntrials, 0U);

        record_ram((4 * ntrials * nb * sizeof(float)) +
                   (ntrials * (sizeof(float) + 2 + 3 * sizeof(uint32_t))));

        const auto n_items = static_cast<std::int64_t>(ntrials);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<float> color_tmp(m_red.active() ? nb : 0);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t item = 0; item < n_items; ++item) {
                init_fold(seed, 0U, static_cast<uint32_t>(item), m_profile, 0.0F,
                          folds.data() + (static_cast<SizeType>(item) * nb),
                          color_tmp);
            }
        }

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto stage = static_cast<uint32_t>(istage);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
                std::vector<float> color_tmp(m_red.active() ? nb : 0);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t item = 0; item < n_items; ++item) {
                    const auto u = static_cast<uint32_t>(item);
                    advance_fold(
                        seed, stage, 0U, u, m_profile, 0.0F,
                        folds.data() + (static_cast<SizeType>(item) * nb),
                        noise.data() + (static_cast<SizeType>(item) * nb),
                        generated.data() + (static_cast<SizeType>(item) * nb),
                        color_tmp);
                }
            }
            score_stage_batch(generated, scores, ntrials, istage, var_in,
                              nthreads);

            const float th0 = base[istage];
            const float th1 = trial[istage];
            uint32_t k_u    = 0;
            for (SizeType i = 0; i < ntrials; ++i) {
                const float sc     = scores[i];
                const uint8_t pass = static_cast<uint8_t>((sc > th0 ? 1U : 0U) |
                                                          (sc > th1 ? 2U : 0U));
                const uint8_t bits = static_cast<uint8_t>(alive[i] & pass);
                alive[i]           = bits;
                if (bits != 0U) {
                    surv_idx[k_u++] = static_cast<uint32_t>(i);
                }
            }
            const SizeType k = acc.add_stage(istage, alive, root);
            if (k == 0 || istage + 1 == m_nstages) {
                break;
            }

            for (uint32_t j = 0; j < k_u; ++j) {
                const uint32_t src = surv_idx[j];
                std::copy_n(generated.data() + (static_cast<SizeType>(src) * nb),
                            nb,
                            next_folds.data() + (static_cast<SizeType>(j) * nb));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            for (uint32_t j = k_u; j < n_u; ++j) {
                auto boot =
                    rng::make_keyed_pcg32(seed, 3U, stage + 1U, 0U, 0U, j);
                const float draw    = rng::unit_interval(boot);
                const uint32_t slot = std::min(
                    static_cast<uint32_t>(draw * static_cast<float>(k_u)),
                    k_u - 1U);
                const uint32_t src = surv_idx[slot];
                std::copy_n(generated.data() + (static_cast<SizeType>(src) * nb),
                            nb,
                            next_folds.data() + (static_cast<SizeType>(j) * nb));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            folds.swap(next_folds);
            alive.swap(next_alive);
            root.swap(next_root);
            var_in += 1.0F;
        }
        return acc.finish();
    }

private:
    void record_ram(uint64_t bytes) const noexcept {
        uint64_t cur = m_peak_ram.load(std::memory_order_relaxed);
        while (bytes > cur &&
               !m_peak_ram.compare_exchange_weak(cur, bytes,
                                                 std::memory_order_relaxed)) {
        }
    }

    void draw_segment_noise(rng::PCG32& gen,
                            float* dst,
                            std::vector<float>& color_tmp) const noexcept {
        if (m_red.active()) {
            rng::NormalSampler::generate(gen, color_tmp, 0.0F, 1.0F);
            m_red.apply(color_tmp.data(), dst);
        } else {
            rng::NormalSampler::generate(gen, std::span<float>(dst, m_nbins),
                                         0.0F, 1.0F);
        }
    }

    void init_fold(uint64_t eval_seed,
                   uint32_t branch,
                   uint32_t trial,
                   std::span<const float> prof,
                   float bias,
                   float* dst,
                   std::vector<float>& color_tmp) const noexcept {
        auto gen = rng::make_keyed_pcg32(eval_seed, 0U, 0U, 0U, branch, trial);
        if (m_prob.score_mode == ScoreMode::kCw2F) {
            std::array<float, 4> z{};
            rng::NormalSampler::generate(gen, z, 0.0F, 1.0F);
            if (branch == 1U) {
                z[0] += bias;
            }
            dst[0] = (z[0] * z[0]) + (z[1] * z[1]) + (z[2] * z[2]) +
                     (z[3] * z[3]);
            return;
        }
        draw_segment_noise(gen, dst, color_tmp);
        if (branch == 1U) {
            for (SizeType j = 0; j < m_nbins; ++j) {
                dst[j] += prof[j] * bias;
            }
        }
    }

    void advance_fold(uint64_t eval_seed,
                      uint32_t stage,
                      uint32_t branch,
                      uint32_t trial,
                      std::span<const float> prof,
                      float bias,
                      const float* in,
                      float* noise_buf,
                      float* out,
                      std::vector<float>& color_tmp) const noexcept {
        auto gen =
            rng::make_keyed_pcg32(eval_seed, 2U, stage, 0U, branch, trial);
        if (m_prob.score_mode == ScoreMode::kCw2F) {
            std::array<float, 4> z{};
            rng::NormalSampler::generate(gen, z, 0.0F, 1.0F);
            if (branch == 1U) {
                z[0] += bias;
            }
            out[0] = in[0] + (z[0] * z[0]) + (z[1] * z[1]) + (z[2] * z[2]) +
                     (z[3] * z[3]);
            return;
        }
        draw_segment_noise(gen, noise_buf, color_tmp);
        const float scale = (branch == 1U) ? bias : 0.0F;
        for (SizeType j = 0; j < m_nbins; ++j) {
            out[j] = in[j] + noise_buf[j] + (scale * prof[j]);
        }
    }

    void score_stage_batch(std::span<const float> generated,
                           std::span<float> scores,
                           SizeType nprofiles,
                           SizeType istage,
                           float var_in,
                           int nthreads) const {
        const float nseg_f = var_in + 1.0F; // = istage + 2
        if (m_prob.score_mode == ScoreMode::kBoxcarGlrt) {
            m_glrt_scorer.score_batch(generated, scores, nprofiles,
                                      std::sqrt(nseg_f), nthreads);
        } else if (is_wlse_mode(m_prob.score_mode)) {
            const float tau = wlse_stage_tau(m_prob.snr_final, istage, m_nstages,
                                             m_prob.wlse_tau_scale);
            m_wlse_scorer.score_batch(generated, scores, nprofiles,
                                      std::sqrt(nseg_f), tau, nthreads);
        } else if (m_prob.score_mode == ScoreMode::kGaussian1D) {
            const float inv_sd = 1.0F / std::sqrt(nseg_f);
            for (SizeType i = 0; i < nprofiles; ++i) {
                scores[i] = generated[i] * inv_sd;
            }
        } else {
            // Standardized 2F: (sum_2F - 4*nseg) / sqrt(8*nseg)
            const float mean   = 4.0F * nseg_f;
            const float inv_sd = 1.0F / std::sqrt(8.0F * nseg_f);
            for (SizeType i = 0; i < nprofiles; ++i) {
                scores[i] = (generated[i] - mean) * inv_sd;
            }
        }
    }

    std::vector<float> simulate_h1_impl(std::span<const float> prof,
                                        float bias,
                                        SizeType ntrials,
                                        uint64_t seed) const {
        if (ntrials < 1 || ntrials > (SizeType{1} << 20U)) {
            throw std::invalid_argument(
                "CpuBankEngine::simulate_h1_scores: ntrials out of [1, 2^20]");
        }
        std::vector<float> out(m_nstages * ntrials, 0.0F);
        record_ram(out.size() * sizeof(float));
        (void)run_h1_trials(prof, bias, ntrials, seed, &out, {}, 0.0F, nullptr);
        return out;
    }

    SizeType run_h1_trials(std::span<const float> prof,
                           float bias,
                           SizeType ntrials,
                           uint64_t eval_seed,
                           std::vector<float>* h1_scores,
                           std::span<const float> thresholds,
                           float min_margin,
                           std::vector<float>* margins) const {
        constexpr SizeType kTile = 64;
        const SizeType nb        = m_nbins;
        const SizeType nstages   = m_nstages;
        const bool prune         = !thresholds.empty();
        SizeType survivors       = 0;
        const SizeType ntiles    = (ntrials + kTile - 1) / kTile;
        const auto ntiles_s      = static_cast<std::int64_t>(ntiles);

#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(m_nthreads) reduction(+ : survivors)
#endif
        {
            std::vector<float> folds(kTile * nb);
            std::vector<float> generated(kTile * nb);
            std::vector<float> noise(kTile * nb);
            std::vector<float> scores(kTile);
            std::vector<float> color_tmp(m_red.active() ? nb : 0);
            const SizeType scratch_len =
                is_wlse_mode(m_prob.score_mode)
                    ? (nb + m_wlse_scorer.max_k + 1)
                    : (m_prob.score_mode == ScoreMode::kBoxcarGlrt
                           ? (nb + m_glrt_scorer.max_k)
                           : 0);
            std::vector<float> scratch(scratch_len);
            std::array<uint32_t, kTile> active_trial{};
            std::array<float, kTile> run_margin{};

#if DTS_HAS_OPENMP
#pragma omp for schedule(dynamic)
#endif
            for (std::int64_t tile_idx = 0; tile_idx < ntiles_s; ++tile_idx) {
                const SizeType base = static_cast<SizeType>(tile_idx) * kTile;
                SizeType n_act      = std::min(kTile, ntrials - base);
                for (SizeType k = 0; k < n_act; ++k) {
                    const auto trial_u = static_cast<uint32_t>(base + k);
                    active_trial[k]    = trial_u;
                    run_margin[k]      = std::numeric_limits<float>::max();
                    init_fold(eval_seed, 1U, trial_u, prof, bias,
                              folds.data() + (k * nb), color_tmp);
                }

                float var_in = 1.0F;
                for (SizeType istage = 0; istage < nstages && n_act > 0;
                     ++istage) {
                    const auto stage = static_cast<uint32_t>(istage);
                    for (SizeType k = 0; k < n_act; ++k) {
                        advance_fold(eval_seed, stage, 1U, active_trial[k],
                                     prof, bias, folds.data() + (k * nb),
                                     noise.data() + (k * nb),
                                     generated.data() + (k * nb), color_tmp);
                    }
                    const float nseg_f = var_in + 1.0F;
                    if (m_prob.score_mode == ScoreMode::kBoxcarGlrt) {
                        const float sd = std::sqrt(nseg_f);
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = m_glrt_scorer.score_one(
                                std::span<const float>(
                                    generated.data() + (k * nb), nb),
                                sd, scratch);
                        }
                    } else if (is_wlse_mode(m_prob.score_mode)) {
                        const float sd  = std::sqrt(nseg_f);
                        const float tau = wlse_stage_tau(
                            m_prob.snr_final, istage, m_nstages,
                            m_prob.wlse_tau_scale);
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = m_wlse_scorer.score_one(
                                std::span<const float>(
                                    generated.data() + (k * nb), nb),
                                sd, tau, scratch);
                        }
                    } else if (m_prob.score_mode == ScoreMode::kGaussian1D) {
                        const float inv_sd = 1.0F / std::sqrt(nseg_f);
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = generated[k] * inv_sd;
                        }
                    } else {
                        const float mean   = 4.0F * nseg_f;
                        const float inv_sd = 1.0F / std::sqrt(8.0F * nseg_f);
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = (generated[k] - mean) * inv_sd;
                        }
                    }

                    if (h1_scores != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*h1_scores)[(istage * ntrials) + active_trial[k]] =
                                scores[k];
                        }
                    }
                    if (!prune) {
                        folds.swap(generated);
                    } else {
                        const float thr   = thresholds[istage];
                        SizeType next_act = 0;
                        for (SizeType k = 0; k < n_act; ++k) {
                            const float m =
                                std::min(run_margin[k], scores[k] - thr);
                            if (m <= min_margin) {
                                if (margins != nullptr) {
                                    (*margins)[active_trial[k]] = m;
                                }
                            } else {
                                active_trial[next_act] = active_trial[k];
                                run_margin[next_act]   = m;
                                std::copy_n(generated.data() + (k * nb), nb,
                                            folds.data() + (next_act * nb));
                                ++next_act;
                            }
                        }
                        n_act = next_act;
                    }
                    var_in += 1.0F;
                }

                if (prune) {
                    if (margins != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*margins)[active_trial[k]] = run_margin[k];
                        }
                    }
                    for (SizeType k = 0; k < n_act; ++k) {
                        if (run_margin[k] > 0.0F) {
                            ++survivors;
                        }
                    }
                }
            }
        }
        return survivors;
    }

    std::vector<StageState>
    evaluate_impl(std::span<const float> thresholds,
                  SizeType ntrials,
                  uint64_t eval_seed,
                  bool h0_only,
                  NoiseGenealogy* genealogy) const {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::evaluate");
        const auto ntrials_u     = static_cast<uint32_t>(ntrials);
        const SizeType nb        = m_nbins;
        const uint32_t branch_hi = h0_only ? 1U : 2U;
        const int nthreads       = m_nthreads;

        std::vector<float> folds(branch_hi * ntrials * nb, 0.0F);
        std::vector<float> generated(branch_hi * ntrials * nb, 0.0F);
        std::vector<float> noise(branch_hi * ntrials * nb, 0.0F);
        std::vector<float> scores(branch_hi * ntrials, 0.0F);
        std::array<uint32_t, 2> n_in = {ntrials_u, ntrials_u};
        std::vector<uint32_t> order(genealogy != nullptr ? ntrials : 0);

        record_ram((3 * branch_hi * ntrials * nb + branch_hi * ntrials) *
                   sizeof(float));

        const auto init_items = static_cast<std::int64_t>(branch_hi * ntrials);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<float> color_tmp(m_red.active() ? nb : 0);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t item = 0; item < init_items; ++item) {
                const auto branch =
                    static_cast<uint32_t>(static_cast<SizeType>(item) / ntrials);
                const auto trial =
                    static_cast<uint32_t>(static_cast<SizeType>(item) % ntrials);
                init_fold(eval_seed, branch, trial, m_profile,
                          (branch == 1U) ? m_bias_snr : 0.0F,
                          folds.data() + (static_cast<SizeType>(item) * nb),
                          color_tmp);
            }
        }

        std::vector<StageState> states(m_nstages);
        StageState prev       = StageState::initial();
        float var_in          = 1.0F;
        const float ntrials_f = static_cast<float>(ntrials);

        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto stage = static_cast<uint32_t>(istage);
            const auto total_items =
                static_cast<std::int64_t>(branch_hi * ntrials);

#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
                std::vector<float> color_tmp(m_red.active() ? nb : 0);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t item = 0; item < total_items; ++item) {
                    const auto branch = static_cast<uint32_t>(
                        static_cast<SizeType>(item) / ntrials);
                    const auto trial = static_cast<uint32_t>(
                        static_cast<SizeType>(item) % ntrials);
                    const uint32_t nsurv = n_in[branch];
                    if (nsurv == 0U) {
                        continue;
                    }
                    uint32_t src = trial;
                    if (trial >= nsurv) {
                        auto boot = rng::make_keyed_pcg32(
                            eval_seed, 3U, stage, 0U, branch, trial);
                        const float u = rng::unit_interval(boot);
                        src = std::min(
                            static_cast<uint32_t>(u * static_cast<float>(nsurv)),
                            nsurv - 1U);
                    }
                    const SizeType src_row =
                        (static_cast<SizeType>(branch) * ntrials) + src;
                    const SizeType out_row = static_cast<SizeType>(item);
                    advance_fold(eval_seed, stage, branch, trial, m_profile,
                                 (branch == 1U) ? m_bias_snr : 0.0F,
                                 folds.data() + (src_row * nb),
                                 noise.data() + (out_row * nb),
                                 generated.data() + (out_row * nb), color_tmp);
                }
            }

            // Score active branches.
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const SizeType off = static_cast<SizeType>(branch) * ntrials;
                if (n_in[branch] == 0U) {
                    std::fill_n(scores.data() + off, ntrials,
                                -std::numeric_limits<float>::max());
                } else {
                    score_stage_batch(
                        std::span<const float>(generated.data() + (off * nb),
                                               ntrials * nb),
                        std::span<float>(scores.data() + off, ntrials), ntrials,
                        istage, var_in, nthreads);
                }
            }

            if (genealogy != nullptr) {
                std::copy_n(scores.data(), ntrials,
                            genealogy->scores.data() + (istage * ntrials));
            }

            const float thr              = thresholds[istage];
            std::array<uint32_t, 2> nout = {0U, ntrials_u};
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const SizeType off = static_cast<SizeType>(branch) * ntrials;
                uint32_t cnt       = 0;
                for (uint32_t t = 0; t < ntrials_u; ++t) {
                    if (scores[off + t] > thr) {
                        std::copy_n(
                            generated.data() + ((off + t) * nb), nb,
                            folds.data() + ((off + cnt) * nb));
                        if (genealogy != nullptr && branch == 0U) {
                            order[cnt] = t;
                        }
                        ++cnt;
                    }
                }
                nout[branch] = cnt;
            }

            if (genealogy != nullptr) {
                genealogy->pass_rate[istage] =
                    static_cast<double>(nout[0]) / static_cast<double>(ntrials);
                if (istage + 1 < m_nstages) {
                    uint32_t* par =
                        genealogy->parent.data() + (istage * ntrials);
                    if (nout[0] == 0U) {
                        // Empty-H0 floor: keep argmax so tree stays populated.
                        const auto best = static_cast<uint32_t>(
                            std::max_element(scores.data(),
                                             scores.data() + ntrials) -
                            scores.data());
                        std::copy_n(generated.data() + (best * nb), nb,
                                    folds.data());
                        nout[0] = 1U;
                        std::fill_n(par, ntrials, best);
                    } else {
                        for (uint32_t t = 0; t < nout[0]; ++t) {
                            par[t] = order[t];
                        }
                        for (uint32_t t = nout[0]; t < ntrials_u; ++t) {
                            auto boot = rng::make_keyed_pcg32(
                                eval_seed, 3U, stage + 1U, 0U, 0U, t);
                            const float u       = rng::unit_interval(boot);
                            const uint32_t slot = std::min(
                                static_cast<uint32_t>(
                                    u * static_cast<float>(nout[0])),
                                nout[0] - 1U);
                            par[t] = order[slot];
                        }
                    }
                }
            }

            const float p_h0 = static_cast<float>(nout[0]) / ntrials_f;
            const float p_h1 =
                h0_only ? 1.0F : (static_cast<float>(nout[1]) / ntrials_f);
            StageState cur = prev.gen_next(
                thr, p_h0, p_h1, m_prob.branching_pattern[istage]);
            states[istage] = cur;
            prev           = cur;

            n_in[0] = nout[0];
            n_in[1] = nout[1];
            var_in += 1.0F;
            if (!h0_only && nout[1] == 0U) {
                break;
            }
        }
        return states;
    }

    ThresholdProblem m_prob;
    int m_nthreads{1};
    SizeType m_nstages{0};
    SizeType m_nbins{1};
    float m_bias_snr{0.0F};
    float m_profile_s0{1.0F};
    std::vector<float> m_profile;
    std::vector<SizeType> m_widths;
    std::vector<float> m_wlse_priors;
    BoxcarGlrtScorer m_glrt_scorer;
    BoxcarWlseScorer m_wlse_scorer;
    RedNoiseColorer m_red;
    mutable std::atomic<uint64_t> m_peak_ram{0};
};

} // namespace

HostSignalBank::HostSignalBank(std::vector<float> scores, SizeType n)
    : m_scores(std::move(scores)),
      m_n(n) {
    if (n == 0 || m_scores.size() % n != 0) {
        throw std::invalid_argument(
            "HostSignalBank: scores must be nstages x n");
    }
}

std::vector<float>
HostSignalBank::margins(std::span<const float> thresholds) const {
    if (thresholds.size() * m_n != m_scores.size()) {
        throw std::invalid_argument(
            "HostSignalBank::margins: one threshold per stage required");
    }
    std::vector<float> out(m_n, std::numeric_limits<float>::max());
    for (SizeType s = 0; s < thresholds.size(); ++s) {
        const float thr = thresholds[s];
        const float* row = m_scores.data() + (s * m_n);
        for (SizeType t = 0; t < m_n; ++t) {
            out[t] = std::min(out[t], row[t] - thr);
        }
    }
    return out;
}

std::vector<float>
HostSignalBank::survivor_minima(std::span<const float> thresholds) const {
    const auto margin = margins(thresholds);
    std::vector<float> minima(thresholds.size(),
                              std::numeric_limits<float>::max());
    for (SizeType s = 0; s < thresholds.size(); ++s) {
        const float* row = m_scores.data() + (s * m_n);
        for (SizeType t = 0; t < m_n; ++t) {
            if (margin[t] > 0.0F) {
                minima[s] = std::min(minima[s], row[t]);
            }
        }
    }
    return minima;
}

void check_schedule(std::span<const float> thresholds,
                    SizeType nstages,
                    SizeType ntrials,
                    std::string_view who) {
    if (thresholds.size() != nstages) {
        throw std::invalid_argument(
            std::string(who) + ": thresholds length must equal nstages");
    }
    if (!utils::all_finite(thresholds)) {
        throw std::invalid_argument(
            std::string(who) + ": thresholds must be finite");
    }
    if (ntrials < 1 || ntrials > (SizeType{1} << 20U)) {
        throw std::invalid_argument(
            std::string(who) + ": ntrials must be in [1, 2^20]");
    }
}

std::unique_ptr<BankEngine> make_bank_cpu(const ThresholdProblem& problem,
                                          const BankConfig& config) {
    return std::make_unique<CpuBankEngine>(problem, config);
}

#if !DTS_ENABLE_CUDA
std::unique_ptr<BankEngine> make_bank_cuda(const ThresholdProblem&,
                                           const BankConfig&) {
    throw std::runtime_error(
        "make_bank_cuda: built without CUDA support (DTS_CUDA=OFF)");
}
bool cuda_available() noexcept { return false; }
#else
bool cuda_available() noexcept { return true; }
#endif

std::unique_ptr<BankEngine> make_bank_engine(const ThresholdProblem& problem,
                                             const BankConfig& config) {
    if (config.exec == Exec::kCuda) {
        return make_bank_cuda(problem, config);
    }
    return make_bank_cpu(problem, config);
}

} // namespace dts
