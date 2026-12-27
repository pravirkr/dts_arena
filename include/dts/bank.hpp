#pragma once

/**
 * @file bank.hpp
 * @brief Shared CPU + CUDA BankEngine interface used by all solvers and the
 * universal fresh-bank evaluator.
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "dts/problem.hpp"
#include "dts/scorer.hpp"
#include "dts/types.hpp"

namespace dts {

/// Per-stage survival & complexity summary (compatible with loki::detection::State).
struct StageState {
    float success_h0{0.0F};
    float success_h1{0.0F};
    float complexity{0.0F};       ///< surviving H0 population n_s at end of stage s
    float complexity_cumul{std::numeric_limits<float>::max()};
    float success_h1_cumul{0.0F};
    float nbranches{0.0F};
    float threshold{-1.0F};
    float cost{std::numeric_limits<float>::max()};
    float threshold_prev{-1.0F};
    float success_h1_cumul_prev{0.0F};
    bool is_empty{true};

    static StageState initial() noexcept {
        StageState s;
        s.success_h0            = 1.0F;
        s.success_h1            = 1.0F;
        s.complexity            = 1.0F;
        s.complexity_cumul      = 1.0F;
        s.success_h1_cumul      = 1.0F;
        s.nbranches             = 1.0F;
        s.threshold             = -1.0F;
        s.cost                  = 1.0F;
        s.threshold_prev        = -1.0F;
        s.success_h1_cumul_prev = 1.0F;
        s.is_empty              = false;
        return s;
    }

    StageState gen_next(float thr,
                        float p_h0,
                        float p_h1,
                        float branch_mult) const noexcept {
        StageState nxt;
        nxt.threshold             = thr;
        nxt.success_h0            = p_h0;
        nxt.success_h1            = p_h1;
        nxt.nbranches             = branch_mult;
        const float scored        = complexity * branch_mult;
        nxt.complexity_cumul      = complexity_cumul + scored;
        nxt.complexity            = scored * p_h0;
        nxt.success_h1_cumul      = success_h1_cumul * p_h1;
        nxt.cost = nxt.success_h1_cumul > 0.0F
                       ? (nxt.complexity_cumul / nxt.success_h1_cumul)
                       : std::numeric_limits<float>::max();
        nxt.threshold_prev        = threshold;
        nxt.success_h1_cumul_prev = success_h1_cumul;
        nxt.is_empty              = false;
        return nxt;
    }
};

/// Largest noise population that survives a stage: max_s n_s.
inline double peak_population(std::span<const StageState> states) noexcept {
    double peak = 0.0;
    for (const auto& st : states) {
        if (!st.is_empty) {
            peak = std::max(peak, static_cast<double>(st.complexity));
        }
    }
    return peak;
}

/// Exact loki cost objective: C = complexity_cumul + w_terminal * complexity.
inline double total_cost(const StageState& terminal, double w_terminal) noexcept {
    if (terminal.is_empty) {
        return std::numeric_limits<double>::max();
    }
    return static_cast<double>(terminal.complexity_cumul) +
           (w_terminal * static_cast<double>(terminal.complexity));
}

/// Noise evaluation genealogy for descent fixed-sample cost accounting.
struct NoiseGenealogy {
    SizeType ntrials{0};
    std::vector<float> scores;     ///< stage-major (nstages x ntrials)
    std::vector<uint32_t> parent;  ///< stage-major: slot in stage s continued by slot t of s+1
    std::vector<double> pass_rate; ///< per-stage H0 survival fraction
};

/// Result of 2-bit union-reference paired H0 audit with Lee-Whiteley variance.
struct PairedAuditResult {
    double delta{0.0};          ///< C(trial) - r * C(base)
    double c_base{0.0};
    double c_trial{0.0};
    double v_hat{0.0};          ///< Lee-Whiteley unbiased variance of delta
    double v_root{0.0};         ///< conservative root-clustered variance
    double eff_roots{0.0};
    double max_root_share{0.0};
    SizeType stages_run{0};
    SizeType final_union_k{0};
};

/// Backend-neutral online Lee-Whiteley distinct-ancestor variance accumulator.
class PairedAuditAccumulator {
public:
    PairedAuditAccumulator(std::span<const float> branching,
                           double r,
                           double w_terminal,
                           SizeType ntrials);

    SizeType add_stage(SizeType istage,
                       std::span<const uint8_t> alive_bits,
                       std::span<const uint32_t> root);

    [[nodiscard]] PairedAuditResult finish() const;

private:
    SizeType m_nstages;
    SizeType m_n;
    double m_n_d;
    double m_r;
    double m_w;
    double m_c0;
    std::vector<double> m_cumul_b;
    std::vector<double> m_x;
    std::vector<double> m_w_acc;
    std::vector<double> m_x_tot;
    double m_u{0.0};
    double m_w_plus{0.0};
    double m_v_hat{0.0};
    double m_c_s{1.0};
    double m_z{1.0};
    double m_c_base{0.0};
    double m_c_trial{0.0};
    SizeType m_stages_run{0};
    SizeType m_final_k{0};
};

/// Unpruned signal bank kept on CPU or GPU (margins and survivor minima only).
class SignalBank {
public:
    SignalBank()                             = default;
    virtual ~SignalBank()                    = default;
    SignalBank(const SignalBank&)            = delete;
    SignalBank& operator=(const SignalBank&) = delete;

    [[nodiscard]] virtual SizeType size() const = 0;
    [[nodiscard]] virtual std::vector<float>
    margins(std::span<const float> thresholds) const = 0;
    [[nodiscard]] virtual std::vector<float>
    survivor_minima(std::span<const float> thresholds) const = 0;
};

/// Host-resident SignalBank over stage-major scores (nstages x n).
class HostSignalBank final : public SignalBank {
public:
    HostSignalBank(std::vector<float> scores, SizeType n);
    [[nodiscard]] SizeType size() const override { return m_n; }
    [[nodiscard]] std::vector<float>
    margins(std::span<const float> thresholds) const override;
    [[nodiscard]] std::vector<float>
    survivor_minima(std::span<const float> thresholds) const override;

private:
    std::vector<float> m_scores;
    SizeType m_n;
};

/// Runtime configuration for a BankEngine instance.
struct BankConfig {
    Exec exec{Exec::kCpu};
    int nthreads{1};
    int device_id{0};
    CudaRngMode cuda_rng{CudaRngMode::kKeyedLut};
};

/// Shared CPU + CUDA simulation and scoring engine for all solvers & evaluator.
class BankEngine {
public:
    virtual ~BankEngine() = default;

    [[nodiscard]] virtual Exec exec() const noexcept                       = 0;
    [[nodiscard]] virtual const ThresholdProblem& problem() const noexcept = 0;
    [[nodiscard]] virtual SizeType nstages() const noexcept                = 0;
    [[nodiscard]] virtual SizeType nbins() const noexcept                  = 0;
    [[nodiscard]] virtual float bias_snr() const noexcept                  = 0;
    [[nodiscard]] virtual float profile_s0() const noexcept                = 0;
    [[nodiscard]] virtual std::span<const float> profile() const noexcept  = 0;
    [[nodiscard]] virtual std::span<const SizeType> widths() const noexcept = 0;
    [[nodiscard]] virtual std::span<const float>
    wlse_priors() const noexcept                                           = 0;

    /// Reset and read accumulated engine telemetry counters.
    virtual void reset_telemetry() const noexcept      = 0;
    [[nodiscard]] virtual Telemetry telemetry() const noexcept = 0;

    /// While the returned handle lives, the engine reuses its scratch buffers
    /// between calls instead of allocating them anew (CUDA; nothing on the CPU).
    [[nodiscard]] virtual std::shared_ptr<void> keep_scratch() const {
        return nullptr;
    }

    /// Unpruned H1 scores, stage-major (nstages x ntrials).
    [[nodiscard]] virtual std::vector<float>
    simulate_h1_scores(SizeType ntrials, uint64_t seed) const = 0;

    /// Signal bank kept on host (CPU) or device (CUDA).
    [[nodiscard]] virtual std::unique_ptr<SignalBank>
    make_signal_bank(SizeType ntrials, uint64_t seed) const {
        return std::make_unique<HostSignalBank>(
            simulate_h1_scores(ntrials, seed), ntrials);
    }

    /// Exact margins for trials staying > min_margin; early-prunes dead trials.
    [[nodiscard]] virtual std::vector<float>
    h1_margins_above(std::span<const float> thresholds,
                     float min_margin,
                     SizeType ntrials,
                     uint64_t seed) const {
        (void)min_margin;
        return make_signal_bank(ntrials, seed)->margins(thresholds);
    }

    /// Count of H1 trials surviving every stage of thresholds (score > thr).
    [[nodiscard]] virtual SizeType
    count_h1_survivors(std::span<const float> thresholds,
                       SizeType ntrials,
                       uint64_t seed) const {
        const auto m = h1_margins_above(thresholds, 0.0F, ntrials, seed);
        SizeType cnt = 0;
        for (const float v : m) {
            cnt += (v > 0.0F) ? 1 : 0;
        }
        return cnt;
    }

    /// Evaluate a frozen schedule on fresh H0 (and optionally H1) banks.
    [[nodiscard]] virtual std::vector<StageState>
    evaluate_schedule(std::span<const float> thresholds,
                      SizeType ntrials,
                      uint64_t seed,
                      bool h0_only = false) const = 0;

    /// H0 evaluation retaining per-stage scores and parent ancestry (descent).
    [[nodiscard]] virtual NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const = 0;

    /// Paired 2-bit union-reference H0 audit (descent).
    [[nodiscard]] virtual PairedAuditResult
    paired_union_audit(std::span<const float> base,
                       std::span<const float> trial,
                       double r,
                       double w_terminal,
                       SizeType ntrials,
                       uint64_t seed) const = 0;

    /// Evaluate H1 survival of a frozen schedule against an arbitrary custom
    /// morphology profile (L2-normalized, length == nbins; pulsar modes only).
    [[nodiscard]] virtual SizeType
    count_h1_survivors_for_profile(std::span<const float> thresholds,
                                   std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const = 0;

    /// Unpruned H1 scores for an arbitrary custom morphology profile.
    [[nodiscard]] virtual std::vector<float>
    simulate_h1_scores_for_profile(std::span<const float> custom_profile,
                                   float target_snr,
                                   SizeType ntrials,
                                   uint64_t seed) const = 0;
};

std::unique_ptr<BankEngine> make_bank_cpu(const ThresholdProblem& problem,
                                          const BankConfig& config = {});

std::unique_ptr<BankEngine> make_bank_cuda(const ThresholdProblem& problem,
                                           const BankConfig& config = {});

std::unique_ptr<BankEngine> make_bank_engine(const ThresholdProblem& problem,
                                             const BankConfig& config = {});

/// Check whether this build has CUDA support enabled.
[[nodiscard]] bool cuda_available() noexcept;

/// Validate schedule thresholds (finite, length == nstages) and ntrials bounds.
void check_schedule(std::span<const float> thresholds,
                    SizeType nstages,
                    SizeType ntrials,
                    std::string_view who);

} // namespace dts
