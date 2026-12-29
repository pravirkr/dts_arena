#pragma once

/**
 * @file solver.hpp
 * @brief Unified solver interfaces for all DTS methods and theoretical
 * yardsticks sharing one BankEngine.
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "dts/bank.hpp"
#include "dts/problem.hpp"
#include "dts/types.hpp"

namespace dts {

/// Delivery status of a solved schedule on its fresh report bank.
enum class Delivery : uint8_t {
    kMet,
    kWithinTolerance,
    kShort,
    kNoPath,
};

inline std::string delivery_to_string(Delivery d) {
    switch (d) {
    case Delivery::kMet:
        return "met";
    case Delivery::kWithinTolerance:
        return "within_tolerance";
    case Delivery::kShort:
        return "short";
    case Delivery::kNoPath:
        return "no_path";
    }
    return "unknown";
}

/// One pass configuration of mode "descent".
struct DescentPass {
    SizeType ntrials{SizeType{1} << 12U};
    float margin{0.6F};
    float step{0.15F};
    SizeType min_block{1};
    SizeType max_block{16};
};

/// Configuration for mode "descent" (loki defaults).
struct DescentConfig {
    double fap{0.0};            ///< Per-fold false-alarm prob floor (0: none)
    float final_threshold{0.0F};
    SizeType nsignal{SizeType{1} << 15U};
    std::vector<DescentPass> passes; ///< Empty => validated 3-level plan
    std::vector<float> start;        ///< Optional warm start (thresholds or zscores)
    bool start_zscores{false};
    SizeType nbank{SizeType{1} << 17U};
    SizeType nnoise{SizeType{1} << 15U};
    int nthreads{1};
    bool disable_pin_guard{false}; ///< For ablation studies (default false: +2 SE)
    /// Compare the result with the analytical start on paired noise trials.
    bool audit{false};
    /// Measure Pd and C of the result on fresh trials. Without it claimed_pd is
    /// that of the pin bank, and claimed_c, claimed_cost and peak_n stay 0.
    bool report{true};
};

/// Configuration for grid-DP modes (legacy, improved, shared, robust).
struct GridConfig {
    SizeType ntrials{1024};
    SizeType nprobs{30};
    float prob_min{0.05F};
    SizeType nthresholds{100};
    float beam_width{2.5F};
    SizeType thres_neigh{10};
    SizeType trials_start{1};
    std::string guess{"analytic"}; ///< "analytic", "pilot", or "window"
    float beam_sigma{3.0F};
    float reach_sigma{1.0F};
    SizeType solve_nbank{SizeType{1} << 17U};
    SizeType solve_nnoise{SizeType{1} << 15U};
    bool run_solve{true}; ///< For shared/robust: run relax/tighten/repair/report
    int nthreads{1};
};

/// Configuration for exact 1D backward distributional DP.
struct Dp1DConfig {
    SizeType grid_l{160};
    SizeType quad_q{40};
    double log_span{10.0};
    /// Transfer the scalar schedule to the engine's maximum score through its
    /// effective template count and pin it on nsignal signal trials.
    bool transfer_to_max{false};
    SizeType nsignal{SizeType{1} << 15U};
};

/// Calibration options (independent re-evaluation of top grid-DP paths).
struct CalibrationConfig {
    SizeType top_k{10};
    SizeType ntrials{SizeType{1} << 14U};
};

/// Uniform output of every DTS solver.
struct SolverResult {
    std::string solver_name;
    std::vector<float> thresholds;        ///< Final schedule gamma[0..M-1]
    std::vector<float> zscores;           ///< (mean - gamma) / sd (when available)
    std::vector<float> search_thresholds; ///< Pre-solve / pre-repair schedule
    double claimed_c{0.0};                ///< Solver's own reported C
    double claimed_pd{0.0};               ///< Solver's own reported Pd
    double claimed_cost{0.0};             ///< C / Pd
    double pd_se{0.0};
    SizeType pd_trials{0};
    double peak_n{0.0};                   ///< max_s n_s on solver's eval states
    Delivery delivery{Delivery::kMet};
    std::vector<StageState> eval_states;
    std::vector<std::pair<std::string, double>> diagnostics;
    Telemetry telemetry;
};

/// Exact one-sided Gaussian FAP threshold.
float fap_threshold(double fap, double ntemplates);

/// Resample z-scores linearly to a different stage count.
std::vector<float> resample_zscores(std::span<const float> zscores,
                                    SizeType nstages);

/// Validated mode "descent" (the loki algorithm, CPU or CUDA bank).
SolverResult solve_descent(const BankEngine& engine,
                           const DescentConfig& config = {});

/// Mode "shared" (CPU OpenMP grid DP + CPU/CUDA fresh-bank solve).
SolverResult solve_shared(const BankEngine& engine,
                          const GridConfig& config = {});

/// Mode "robust" (2-pass shared + shortlist/block refinement).
SolverResult solve_robust(const BankEngine& engine,
                          const GridConfig& config = {});

/// Mode "improved" (1 sim per parent cell; reproduces winner's curse).
SolverResult solve_improved(const BankEngine& engine,
                            const GridConfig& config = {},
                            bool calibrate = false,
                            const CalibrationConfig& cal_cfg = {});

/// One backtracked complete path from the improved grid DP.
struct GridTracePath {
    std::vector<float> thresholds;
    std::vector<double> stage_n;
    std::vector<double> stage_pd;
    double final_c{0.0};
    double final_pd{0.0};
    double final_cost{0.0};
    SizeType prob_bin{0};
};

/// Full DP table trace of mode "improved" (all complete paths, beam, and frontier).
struct GridTrace {
    std::vector<float> thresholds_grid;
    std::vector<float> probs_grid;
    std::vector<float> guess_path;
    std::vector<float> beam_lo;
    std::vector<float> beam_hi;
    std::vector<GridTracePath> paths;
    std::vector<SizeType> frontier_indices;
    double solve_ms{0.0};
};

/// Run mode "improved" grid DP and return all complete paths with Pd >= min_prob,
/// the beam bounds, and the minimum-cost path per occupied probability bin.
GridTrace trace_improved(const BankEngine& engine,
                         const GridConfig& config = {},
                         float min_prob = 0.001F);

/// Mode "legacy" (1 MC sim per transition; historical reference).
SolverResult solve_legacy(const BankEngine& engine,
                          const GridConfig& config = {});

/// Mode "determine_scheme" (fixed per-stage survival probabilities).
SolverResult solve_determine(const BankEngine& engine,
                             std::span<const float> survive_probs,
                             SizeType ntrials = 4096);

/// Exact 1D backward distributional DP.
/// Returns the exact global optimum for kGaussian1D (and optionally transfers
/// to boxcar maxima when transfer_to_max = true).
SolverResult solve_dp1d(const BankEngine& engine,
                        const Dp1DConfig& config = {});

/// Exact backward recursion of mode "fstat": the schedule with the least C at
/// Pd = min_pd (or the least C / Pd under policy "free") of all that cut on
/// the score. No trials; claimed C and Pd are computed, not estimated.
SolverResult solve_dp_fstat(const BankEngine& engine);

/// Marginal single-template Gaussian lower bound:
///   C >= (1 + B_0) + sum_s a_s Phi(Phi^{-1}(min_pd) - delta * sqrt(s+2)).
double gaussian_lower_bound(const ThresholdProblem& problem,
                            double per_segment_drift);

} // namespace dts
