#pragma once

/**
 * @file grid_common.hpp
 * @brief Internal shared helpers for grid-DP and forward-walk solvers
 * (legacy, improved, shared, robust, determine_scheme).
 */

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "dts/bank.hpp"
#include "dts/solver.hpp"
#include "dts/types.hpp"

namespace dts::solvers {

struct BeamBounds {
    std::vector<float> lo;
    std::vector<float> hi;
};

struct PilotStats {
    BeamBounds window;
    std::vector<float> guess;
    std::vector<float> sigma;
};

std::vector<float>
compute_thresholds(float snr_start, float snr_final, SizeType nthresholds);

std::vector<float> compute_probs(SizeType nprobs, float prob_min);

std::vector<float>
shared_probability_grid(float min_pd, SizeType n_above, SizeType max_below = 16);

std::vector<float> trials_scheme(std::span<const float> branching_pattern,
                                 SizeType trials_start = 1,
                                 float min_trials      = 1e10F);

std::vector<float> guess_scheme(SizeType nstages,
                                float snr_bound,
                                std::span<const float> branching_pattern,
                                SizeType trials_start = 1,
                                float min_trials      = 1e10F);

BeamBounds centred_beam(std::span<const float> guess_path,
                        float beam_width,
                        float snr_max);

PilotStats compute_pilot_stats(std::span<const float> h1_scores,
                               SizeType ntrials,
                               SizeType nstages,
                               std::span<const float> branching_pattern,
                               SizeType trials_start,
                               float prob_min,
                               float eps = 0.02F);

BeamBounds guided_beam(const BeamBounds& window,
                       std::span<const float> guess_path,
                       std::span<const float> sigma,
                       float width);

inline bool within_reach(float cur,
                         float guess_cur,
                         float prev,
                         float guess_prev,
                         float sigma_cur,
                         float reach) noexcept {
    const float d = (cur - guess_cur) - (prev - guess_prev);
    return std::abs(d) <= reach * sigma_cur;
}

std::vector<SizeType>
beam_indices(std::span<const float> thresholds, float lo, float hi);

SizeType find_nearest_index(std::span<const float> sorted, float val) noexcept;
IndexType find_lower_bin_index(std::span<const float> sorted,
                               float val) noexcept;

std::vector<SizeType> find_neighbouring_indices(std::span<const SizeType> idx,
                                                SizeType target_idx,
                                                SizeType num);

double terminal_rank(const StageState& s, double w_terminal) noexcept;

SizeType best_terminal_cell(std::span<const StageState> states,
                            SizeType nstages,
                            SizeType nthresholds,
                            SizeType nprobs,
                            float min_pd,
                            double w_terminal);

std::vector<float> backtrack_path(std::span<const StageState> states,
                                  std::span<const float> thresholds,
                                  std::span<const float> probs,
                                  SizeType nstages,
                                  SizeType nthresholds,
                                  SizeType nprobs,
                                  SizeType terminal_cell);

std::vector<StageState> backtrack_states(std::span<const StageState> states,
                                         std::span<const float> thresholds,
                                         std::span<const float> probs,
                                         SizeType nstages,
                                         SizeType nthresholds,
                                         SizeType nprobs,
                                         SizeType terminal_cell);

std::vector<float> cost_to_go_scheme(std::span<const StageState> states,
                                     std::span<const float> thresholds,
                                     std::span<const float> probs,
                                     SizeType nstages,
                                     SizeType nthresholds,
                                     SizeType nprobs,
                                     float pd_max_factor  = 8.0F,
                                     SizeType half_window = 4,
                                     double w_terminal    = 0.0);

float relax_schedule(std::vector<float>& thresholds,
                     const SignalBank& bank,
                     double target);

std::pair<SizeType, SizeType> tighten_schedule(std::vector<float>& thresholds,
                                               const SignalBank& bank);

/// Lightweight CPU fold simulator & scorer helper shared by CPU DP solvers.
struct CpuFoldSim {
    const ThresholdProblem& prob;
    SizeType nbins{1};
    SizeType nstages{0};
    float bias_snr{0.0F};
    std::vector<float> profile;
    std::vector<SizeType> widths;
    std::vector<float> wlse_priors;
    BoxcarGlrtScorer glrt;
    BoxcarWlseScorer wlse;

    explicit CpuFoldSim(const BankEngine& engine);

    void init_folds(std::vector<float>& out,
                    SizeType ntrials,
                    bool is_h1,
                    uint64_t seed,
                    uint32_t purpose,
                    uint32_t branch_tag) const;

    void advance_and_score(const std::vector<float>& prev_folds,
                           SizeType n_prev,
                           std::vector<float>& out_folds,
                           std::vector<float>& out_scores,
                           SizeType ntrials,
                           SizeType istage,
                           bool is_h1,
                           uint64_t seed,
                           uint32_t purpose,
                           uint32_t parent_tag,
                           uint32_t target_tag,
                           int nthreads) const;
};

/// Run one pass of mode "shared" grid DP on CPU, returning the DP states,
/// threshold grid, prob grid, and best terminal cell.
struct SharedPassOutput {
    std::vector<StageState> states;
    std::vector<float> thresholds;
    std::vector<float> probs;
    std::vector<float> h1_scores;
    SizeType best_cell{0};
    std::vector<float> best_path;
};

SharedPassOutput run_shared_pass(const BankEngine& engine,
                                 const GridConfig& cfg,
                                 const std::vector<float>* custom_guess,
                                 uint64_t pass_seed,
                                 const std::vector<float>* cost_to_go = nullptr);

/// Shared fresh-bank relax/tighten/repair/report post-processing (solve_scheme).
SolverResult finalize_grid_solution(const BankEngine& engine,
                                    const std::string& solver_name,
                                    std::vector<float> search_thresholds,
                                    double search_c,
                                    double search_pd,
                                    SizeType solve_nbank,
                                    SizeType solve_nnoise,
                                    double solve_ms_so_far);

} // namespace dts::solvers
