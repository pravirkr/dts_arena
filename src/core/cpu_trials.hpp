#pragma once

/**
 * @file cpu_trials.hpp
 * @brief One simulated trial on the CPU, for every ScoreMode: the segment it
 * gains per stage and its score. Shared by the bank engine and the grid
 * solvers. Internal.
 */

#include <span>
#include <vector>

#include "dts/keyed_rng.hpp"
#include "dts/problem.hpp"
#include "dts/scorer.hpp"
#include "dts/types.hpp"

namespace dts::detail {

/// Impulse response of the circulant filter that gives white noise the PSD
/// 1 + q min(k, N - k)^-alpha for k >= 1 (1 at k = 0). Empty when q is 0.
std::vector<float> red_noise_kernel(SizeType nbins, float alpha, float q);

class CpuTrials {
public:
    explicit CpuTrials(const ThresholdProblem& problem);

    /// Bins of a fold (1 for the scalar modes).
    [[nodiscard]] SizeType nbins() const noexcept { return m_nbins; }
    [[nodiscard]] const SignalModel& signal() const noexcept {
        return m_signal;
    }

    /// out = in + noise of @p gen + @p bias * @p profile; @p in may be null
    /// (the first segment). @p noise holds noise_size() floats. The cw_2f mode
    /// adds the 2F of one segment with noncentrality bias^2.
    void add_segment(rng::PCG32& gen,
                     const float* in,
                     std::span<const float> profile,
                     float bias,
                     std::span<float> noise,
                     float* out) const noexcept;
    [[nodiscard]] SizeType noise_size() const noexcept {
        return m_red_kernel.empty() ? m_nbins : 2 * m_nbins;
    }

    /// Scores @p nprofiles folds of stage @p istage (istage + 2 segments).
    void score_stage(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     SizeType istage,
                     int nthreads) const;

private:
    ScoreMode m_mode;
    float m_snr_final;
    float m_tau_scale;
    SizeType m_nstages;
    SizeType m_nbins{1};
    SignalModel m_signal;
    std::vector<float> m_red_kernel;
    BoxcarGlrtScorer m_glrt;
    DoubleBoxcarScorer m_double;
    BoxcarWlseScorer m_wlse;
};

} // namespace dts::detail
