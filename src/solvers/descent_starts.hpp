#pragma once

/**
 * @file descent_starts.hpp
 * @brief The schedules a descent can start from. Internal.
 */

#include <span>
#include <vector>

#include "dts/types.hpp"
#include "solvers/descent_samples.hpp"

namespace dts::detail {

/// Optimal likelihood-ratio bounds of the one-template model.
struct ScalarBounds {
    /// Log bound of every stage. A last stage that costs nothing (w_terminal
    /// 0) has no bound and is left out, so this may be one short, or empty.
    std::vector<double> log_bound;
    /// Distribution of the first stage's log price K_0 on the grid
    /// log_bound[0] + j * step (all mass at j = 0 if there is no bound).
    std::vector<double> mass;
    double step{0.0};
};

/// Backward recursion of the one-template model for the branching factors
/// @p branching and the cumulative signal drifts @p d, on @p nbins + 1 price
/// nodes over @p log_span and @p nquad Gaussian nodes.
ScalarBounds solve_scalar_backward(std::span<const float> branching,
                                   std::span<const double> d,
                                   double w_terminal,
                                   int nbins       = 160,
                                   int nquad       = 40,
                                   double log_span = 10.0);

/// The same signal z-score at every stage, with Pd near @p target.
std::vector<float> flat_start(const SignalSample& signal, double target);

/// The shape the solutions of long branching patterns share, in z-scores
/// against the fraction of the stages done:
/// loose at the very first stages, at the mean signal score soon after, then
/// rising steadily to the end.
std::vector<float> smooth_start(const SignalSample& signal);

/// The optimum of a one-dimensional model of the search for @p branching
/// (one template with the signal's drift), transferred to the maximum over
/// an effective number of templates and shifted to Pd = @p target. Empty for
/// a single stage or when the model has no finite solution.
std::vector<float> analytical_start(const SignalSample& signal,
                                    std::span<const float> branching,
                                    double target,
                                    double w_terminal,
                                    int nbins       = 160,
                                    int nquad       = 40,
                                    double log_span = 10.0);

} // namespace dts::detail
