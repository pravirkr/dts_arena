#pragma once

/**
 * @file evaluator.hpp
 * @brief Universal, solver-agnostic fresh-bank evaluator (zero winner's curse).
 *
 * Grades any threshold vector gamma[0..M-1] on fresh H0 (default 2^19) and
 * fresh H1 (default 2^18) banks on CPU or CUDA.
 */

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "dts/bank.hpp"
#include "dts/problem.hpp"
#include "dts/types.hpp"

namespace dts {

/// One pulse morphology for multi-shape evaluation (e.g. ref10, nar02, del1,
/// wid28, wid45, dblS, dblA).
struct MorphologySpec {
    std::string name;
    std::vector<float> profile; ///< L2-normalized profile of length nbins
    float target_snr{10.0F};    ///< Matched final boxcar S/N
};

/// Build the standard 7-morphology test suite for a given nbins and target_snr
/// (EP_joint_pruning.md: ref10, nar02, del1, wid28, wid45, dblS, dblA).
std::vector<MorphologySpec> standard_7_morphologies(SizeType nbins,
                                                    float target_snr);

/// Single-schedule fresh-bank evaluation report.
struct EvalReport {
    double real_c{0.0};
    double real_pd{0.0};
    double real_pd_se{0.0};
    double real_cost{0.0};        ///< real_c / real_pd
    double peak_n{0.0};           ///< max_s n_s (tracks loki max_sugg VRAM)
    SizeType peak_stage{0};
    double claimed_c{0.0};
    double claimed_pd{0.0};
    double wc_c_error{0.0};       ///< claimed_c / real_c - 1
    double wc_pd_error{0.0};      ///< claimed_pd / real_pd - 1
    std::vector<double> stage_n;  ///< n_s per stage
    std::vector<double> stage_scored; ///< B_s * n_{s-1} per stage (for EP wall-clock model)
    std::vector<StageState> states;
    Telemetry telemetry;
};

/// Simultaneous 7-morphology evaluation report (Call7, binder, maxL/L0).
struct MultiShapeReport {
    double real_c{0.0};
    double peak_n{0.0};
    std::vector<std::string> shape_names;
    std::vector<double> shape_pds;
    std::vector<double> shape_pd_ses;
    std::vector<double> shape_l; ///< C / Pd_m per shape
    double max_l{0.0};           ///< worst-case multi-pass complexity across shapes
    std::string worst_l_shape;
    std::vector<double> stage_scored;
    Telemetry telemetry;
};

/// Configuration for FreshBankEvaluator.
struct EvaluatorConfig {
    SizeType n_h0{SizeType{1} << 19U};
    SizeType n_h1{SizeType{1} << 18U};
    uint64_t seed{0xE7A100001ULL};
};

/// Solver-agnostic fresh-bank evaluator.
class FreshBankEvaluator {
public:
    using Config = EvaluatorConfig;

    explicit FreshBankEvaluator(const BankEngine& engine,
                                Config config = {});

    /// Grade any schedule gamma[0..M-1] on fresh H0 & H1 banks.
    [[nodiscard]] EvalReport
    evaluate(std::span<const float> thresholds,
             double claimed_c = 0.0,
             double claimed_pd = 0.0,
             uint64_t seed_override = 0) const;

    /// Grade any schedule simultaneously across a list of pulse morphologies.
    [[nodiscard]] MultiShapeReport
    evaluate_morphologies(std::span<const float> thresholds,
                          std::span<const MorphologySpec> morphologies,
                          uint64_t seed_override = 0) const;

    /// Shift a schedule uniformly in signal-SD units so its fresh-bank Pd on
    /// the reference morphology matches target_pd (for matched C/C0 comparison).
    [[nodiscard]] std::vector<float>
    pin_to_target(std::span<const float> thresholds,
                  double target_pd,
                  SizeType cal_trials = SizeType{1} << 17U,
                  uint64_t seed_override = 0) const;

private:
    const BankEngine& m_engine;
    Config m_cfg;
};

} // namespace dts
