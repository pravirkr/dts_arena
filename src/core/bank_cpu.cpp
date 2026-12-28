#include "dts/bank.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "core/cpu_trials.hpp"
#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

class CpuBankEngine final : public BankEngine {
public:
    CpuBankEngine(const ThresholdProblem& prob, const BankConfig& cfg)
        : m_prob((prob.validate(1), prob)),
          m_nthreads(std::max(1, cfg.nthreads)),
          m_nstages(prob.nstages()),
          m_trials(prob),
          m_nbins(m_trials.nbins()),
          m_signal(m_trials.signal()) {}

    Exec exec() const noexcept override { return Exec::kCpu; }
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
        m_peak_ram.store(0, std::memory_order_relaxed);
    }

    Telemetry telemetry() const noexcept override {
        Telemetry t;
        t.peak_ram_bytes = m_peak_ram.load(std::memory_order_relaxed);
        return t;
    }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        return simulate_h1_impl(m_signal.profile, m_signal.bias_snr, ntrials,
                                seed);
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
        const float bias = custom_profile_bias(custom_profile, m_signal.widths,
                                               target_snr, m_nstages);
        return simulate_h1_impl(custom_profile, bias, ntrials, seed);
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::h1_margins_above");
        std::vector<float> margins(ntrials, 0.0F);
        (void)run_h1_trials(m_signal.profile, m_signal.bias_snr, ntrials, seed,
                            nullptr, thresholds, min_margin, &margins);
        return margins;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const override {
        check_schedule(thresholds, m_nstages, ntrials,
                       "CpuBankEngine::count_h1_survivors");
        return run_h1_trials(m_signal.profile, m_signal.bias_snr, ntrials, seed,
                             nullptr, thresholds, 0.0F, nullptr);
    }

    SizeType
    count_h1_survivors_for_profile(std::span<const float> thresholds,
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
        const float bias = custom_profile_bias(custom_profile, m_signal.widths,
                                               target_snr, m_nstages);
        return run_h1_trials(custom_profile, bias, ntrials, seed, nullptr,
                             thresholds, 0.0F, nullptr);
    }

    std::vector<StageState> evaluate_schedule(std::span<const float> thresholds,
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
        std::vector<float> scores(ntrials, 0.0F);
        std::vector<uint8_t> alive(ntrials, 3U);
        std::vector<uint32_t> root(ntrials);
        std::iota(root.begin(), root.end(), 0U);

        std::vector<float> next_folds(ntrials * nb, 0.0F);
        std::vector<uint8_t> next_alive(ntrials, 0U);
        std::vector<uint32_t> next_root(ntrials, 0U);
        std::vector<uint32_t> surv_idx(ntrials, 0U);

        record_ram((3 * ntrials * nb * sizeof(float)) +
                   (ntrials * (sizeof(float) + 2 + 3 * sizeof(uint32_t))));

        const auto n_items = static_cast<std::int64_t>(ntrials);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<float> noise(m_trials.noise_size());
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t item = 0; item < n_items; ++item) {
                init_fold(seed, 0U, static_cast<uint32_t>(item),
                          m_signal.profile, 0.0F, noise,
                          folds.data() + (static_cast<SizeType>(item) * nb));
            }
        }

        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto stage = static_cast<uint32_t>(istage);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
                std::vector<float> noise(m_trials.noise_size());
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t item = 0; item < n_items; ++item) {
                    const auto u = static_cast<uint32_t>(item);
                    advance_fold(
                        seed, stage, 0U, u, m_signal.profile, 0.0F,
                        folds.data() + (static_cast<SizeType>(item) * nb),
                        noise,
                        generated.data() + (static_cast<SizeType>(item) * nb));
                }
            }
            m_trials.score_stage(generated, scores, ntrials, istage, nthreads);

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
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nb), nb,
                    next_folds.data() + (static_cast<SizeType>(j) * nb));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            for (uint32_t j = k_u; j < n_u; ++j) {
                const uint32_t src =
                    surv_idx[resampled_slot(seed, stage + 1U, 0U, j, k_u)];
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nb), nb,
                    next_folds.data() + (static_cast<SizeType>(j) * nb));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            folds.swap(next_folds);
            alive.swap(next_alive);
            root.swap(next_root);
        }
        return acc.finish();
    }

private:
    void record_ram(uint64_t bytes) const noexcept {
        uint64_t cur = m_peak_ram.load(std::memory_order_relaxed);
        while (bytes > cur && !m_peak_ram.compare_exchange_weak(
                                  cur, bytes, std::memory_order_relaxed)) {
        }
    }

    void init_fold(uint64_t eval_seed,
                   uint32_t branch,
                   uint32_t trial,
                   std::span<const float> prof,
                   float bias,
                   std::span<float> noise,
                   float* dst) const noexcept {
        auto gen = rng::make_keyed_pcg32(eval_seed, 0U, 0U, 0U, branch, trial);
        m_trials.add_segment(gen, nullptr, prof, bias, noise, dst);
    }

    void advance_fold(uint64_t eval_seed,
                      uint32_t stage,
                      uint32_t branch,
                      uint32_t trial,
                      std::span<const float> prof,
                      float bias,
                      const float* in,
                      std::span<float> noise,
                      float* out) const noexcept {
        auto gen =
            rng::make_keyed_pcg32(eval_seed, 2U, stage, 0U, branch, trial);
        m_trials.add_segment(gen, in, prof, bias, noise, out);
    }

    /// The survivor, of @p nsurv, that slot @p trial continues when it has
    /// none of its own: a draw from the stream of its stage and branch.
    static uint32_t resampled_slot(uint64_t seed,
                                   uint32_t stage,
                                   uint32_t branch,
                                   uint32_t trial,
                                   uint32_t nsurv) noexcept {
        auto gen = rng::make_keyed_pcg32(seed, 3U, stage, 0U, branch, trial);
        const float u = rng::unit_interval(gen);
        return std::min(static_cast<uint32_t>(u * static_cast<float>(nsurv)),
                        nsurv - 1U);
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
            std::vector<float> scores(kTile);
            std::vector<float> noise(m_trials.noise_size());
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
                    init_fold(eval_seed, 1U, trial_u, prof, bias, noise,
                              folds.data() + (k * nb));
                }

                for (SizeType istage = 0; istage < nstages && n_act > 0;
                     ++istage) {
                    const auto stage = static_cast<uint32_t>(istage);
                    for (SizeType k = 0; k < n_act; ++k) {
                        advance_fold(eval_seed, stage, 1U, active_trial[k],
                                     prof, bias, folds.data() + (k * nb), noise,
                                     generated.data() + (k * nb));
                    }
                    m_trials.score_stage(
                        std::span<const float>(generated).first(n_act * nb),
                        std::span<float>(scores).first(n_act), n_act, istage,
                        /*nthreads=*/1);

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

    std::vector<StageState> evaluate_impl(std::span<const float> thresholds,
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
        std::vector<float> scores(branch_hi * ntrials, 0.0F);
        std::array<uint32_t, 2> n_in = {ntrials_u, ntrials_u};
        std::vector<uint32_t> order(genealogy != nullptr ? ntrials : 0);

        record_ram((2 * branch_hi * ntrials * nb + branch_hi * ntrials) *
                   sizeof(float));

        const auto init_items = static_cast<std::int64_t>(branch_hi * ntrials);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<float> noise(m_trials.noise_size());
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t item = 0; item < init_items; ++item) {
                const auto branch = static_cast<uint32_t>(
                    static_cast<SizeType>(item) / ntrials);
                const auto trial = static_cast<uint32_t>(
                    static_cast<SizeType>(item) % ntrials);
                init_fold(eval_seed, branch, trial, m_signal.profile,
                          (branch == 1U) ? m_signal.bias_snr : 0.0F, noise,
                          folds.data() + (static_cast<SizeType>(item) * nb));
            }
        }

        std::vector<StageState> states(m_nstages);
        StageState prev       = StageState::initial();
        const float ntrials_f = static_cast<float>(ntrials);

        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto stage = static_cast<uint32_t>(istage);
            const auto total_items =
                static_cast<std::int64_t>(branch_hi * ntrials);

#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
                std::vector<float> noise(m_trials.noise_size());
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
                        src = resampled_slot(eval_seed, stage, branch, trial,
                                             nsurv);
                    }
                    if (genealogy != nullptr && istage > 0) {
                        genealogy->parent[((istage - 1) * ntrials) + trial] =
                            order[src];
                    }
                    const SizeType src_row =
                        (static_cast<SizeType>(branch) * ntrials) + src;
                    const SizeType out_row = static_cast<SizeType>(item);
                    advance_fold(eval_seed, stage, branch, trial,
                                 m_signal.profile,
                                 (branch == 1U) ? m_signal.bias_snr : 0.0F,
                                 folds.data() + (src_row * nb), noise,
                                 generated.data() + (out_row * nb));
                }
            }

            // Score active branches.
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const SizeType off = static_cast<SizeType>(branch) * ntrials;
                if (n_in[branch] == 0U) {
                    std::fill_n(scores.data() + off, ntrials,
                                -std::numeric_limits<float>::max());
                } else {
                    m_trials.score_stage(
                        std::span<const float>(generated.data() + (off * nb),
                                               ntrials * nb),
                        std::span<float>(scores.data() + off, ntrials), ntrials,
                        istage, nthreads);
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
                        std::copy_n(generated.data() + ((off + t) * nb), nb,
                                    folds.data() + ((off + cnt) * nb));
                        if (genealogy != nullptr && branch == 0U) {
                            order[cnt] = t;
                        }
                        ++cnt;
                    }
                }
                // No noise survivor: keep the best trial, counted as one, so
                // that the later stages still have a population.
                if (branch == 0U && cnt == 0U) {
                    const auto best = static_cast<uint32_t>(
                        std::max_element(scores.data(),
                                         scores.data() + ntrials) -
                        scores.data());
                    std::copy_n(generated.data() + (best * nb), nb,
                                folds.data());
                    if (genealogy != nullptr) {
                        order[0] = best;
                    }
                    cnt = 1U;
                }
                nout[branch] = cnt;
            }

            if (genealogy != nullptr) {
                genealogy->pass_rate[istage] =
                    static_cast<double>(nout[0]) / static_cast<double>(ntrials);
            }

            const float p_h0 = static_cast<float>(nout[0]) / ntrials_f;
            const float p_h1 =
                h0_only ? 1.0F : (static_cast<float>(nout[1]) / ntrials_f);
            StageState cur = prev.gen_next(thr, p_h0, p_h1,
                                           m_prob.branching_pattern[istage]);
            states[istage] = cur;
            prev           = cur;

            n_in[0] = nout[0];
            n_in[1] = nout[1];
            if (!h0_only && nout[1] == 0U) {
                break;
            }
        }
        return states;
    }

    ThresholdProblem m_prob;
    int m_nthreads{1};
    SizeType m_nstages{0};
    detail::CpuTrials m_trials;
    SizeType m_nbins{1};
    const SignalModel& m_signal; ///< of m_trials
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
        const float thr  = thresholds[s];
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
        throw std::invalid_argument(std::string(who) +
                                    ": thresholds length must equal nstages");
    }
    if (!utils::all_finite(thresholds)) {
        throw std::invalid_argument(std::string(who) +
                                    ": thresholds must be finite");
    }
    if (ntrials < 1 || ntrials > (SizeType{1} << 20U)) {
        throw std::invalid_argument(std::string(who) +
                                    ": ntrials must be in [1, 2^20]");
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
        if (problem.score_mode == ScoreMode::kFstat) {
            throw std::invalid_argument(
                "make_bank_engine: score_mode 'fstat' runs on the CPU only");
        }
        return make_bank_cuda(problem, config);
    }
    return make_bank_cpu(problem, config);
}

} // namespace dts
