#include "dts/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "dts/keyed_rng.hpp"
#include "solvers/descent_samples.hpp"
#include "solvers/descent_starts.hpp"

namespace dts {

namespace {

inline double normal_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

inline double normal_quantile(double p) noexcept {
    if (p <= 0.5) {
        return -rng::upper_normal_quantile_f64(std::max(p, 1e-15));
    }
    return rng::upper_normal_quantile_f64(std::max(1.0 - p, 1e-15));
}

/// Threshold of a stage without a cut: far below any score.
constexpr float kNoCut = -10.0F;

constexpr uint64_t kSignalTransfer = 0xD1D00001ULL;
constexpr uint64_t kNoiseReport    = 0xD1D00002ULL;
constexpr SizeType kReportNoise    = SizeType{1} << 15U;

/// Replaces the scalar schedule of @p out by its transfer to the engine's
/// maximum score: the effective template count from the first stage's mean,
/// the likelihood ratio of the maximum inverted at every stage, and a common
/// shift, in signal standard deviations, to Pd = @p target on nsignal trials.
void transfer_to_max(const BankEngine& engine,
                     const Dp1DConfig& config,
                     double target,
                     int nbins,
                     int nquad,
                     SolverResult& out) {
    const auto& prob = engine.problem();
    const SizeType m = engine.nstages();
    const detail::SignalSample signal(
        engine.simulate_h1_scores(config.nsignal,
                                  rng::derive_seed(prob.seed, kSignalTransfer)),
        m, config.nsignal);
    std::vector<float> g;
    if (m == 1 && static_cast<double>(prob.w_terminal) == 0.0) {
        g.assign(1, kNoCut);
    } else {
        g = detail::analytical_start(signal, prob.branching_pattern, target,
                                     static_cast<double>(prob.w_terminal),
                                     nbins, nquad, config.log_span);
        if (g.empty()) {
            // One stage, or no finite transfer: only the pin decides.
            g = signal.mean();
            signal.pin_sd(g, target);
        }
    }
    out.solver_name = "dp1d_transfer";
    out.thresholds  = std::move(g);
    out.claimed_pd  = signal.pd(out.thresholds);
    out.pd_trials   = config.nsignal;
    out.pd_se = std::sqrt(out.claimed_pd * (1.0 - out.claimed_pd) /
                          static_cast<double>(config.nsignal));
}

} // namespace

double gaussian_lower_bound(const ThresholdProblem& problem,
                            double per_segment_drift) {
    const auto& bp = problem.branching_pattern;
    const SizeType m = bp.size();
    const double z_p = normal_quantile(static_cast<double>(problem.min_pd));
    const double w   = static_cast<double>(problem.w_terminal);

    double c = 1.0 + static_cast<double>(bp[0]);
    double a = static_cast<double>(bp[0]);
    for (SizeType s = 0; s < m; ++s) {
        const double charge =
            (s + 1 < m) ? (a * static_cast<double>(bp[s + 1])) : (w * a);
        const double d_s = per_segment_drift * std::sqrt(static_cast<double>(s + 2));
        c += charge * normal_cdf(z_p - d_s);
        if (s + 1 < m) {
            a *= static_cast<double>(bp[s + 1]);
        }
    }
    return c;
}

SolverResult solve_dp1d(const BankEngine& engine, const Dp1DConfig& config) {
    engine.reset_telemetry();
    const auto t0    = std::chrono::steady_clock::now();
    const auto& prob = engine.problem();
    const auto& bp   = prob.branching_pattern;
    const SizeType m = bp.size();
    const double w   = static_cast<double>(prob.w_terminal);
    const double p   = static_cast<double>(prob.min_pd);

    const int kL = static_cast<int>(std::max<SizeType>(16, config.grid_l));
    const int kQ = static_cast<int>(std::max<SizeType>(16, config.quad_q));

    // Per-segment signal drift delta: snr_final / sqrt(M + 1)
    const double delta = static_cast<double>(prob.snr_final) /
                         std::sqrt(static_cast<double>(m + 1));
    std::vector<double> d(m);
    for (SizeType s = 0; s < m; ++s) {
        d[s] = delta * std::sqrt(static_cast<double>(s + 2));
    }

    // Backward distributional recursion for the log price of every stage. A
    // last stage that costs nothing has none: nothing is cut there.
    const auto bounds = detail::solve_scalar_backward(
        bp, d, static_cast<double>(prob.w_terminal), kL, kQ, config.log_span);
    const auto& r    = bounds.log_bound;
    const auto& mass = bounds.mass;
    const double dx  = bounds.step;

    // Form distribution of log T = log(K_0 / Lambda_0) under H1:
    //   log Lambda_0 ~ N(+d_0^2 / 2, d_0^2), so -log Lambda_0 ~ N(-d_0^2/2, d_0^2).
    // Compute exact (Pd(ell), C(ell)) directly by integrating over (j, i).
    const double c0 = 1.0 + static_cast<double>(bp[0]);
    const double t0_var = d[0] * d[0];
    const double sig0   = d[0];
    // Evaluate F_T(lambda) and E_1[T * 1_{T < lambda}] for any log-lambda = ell.
    auto eval_ell = [&](double ell) -> std::pair<double, double> {
        if (r.empty()) {
            return {1.0, c0}; // one free stage: every trial passes
        }
        double pd_val = 0.0;
        double e_t    = 0.0;
        // For each K_0 = exp(r[0] + j*dx), T = K_0 / Lambda_0 < exp(ell)
        // <=> log Lambda_0 > r[0] + j*dx - ell
        // <=> (d_0 * Z + d_0^2/2) > r[0] + j*dx - ell  (Z ~ N(0, 1))
        // <=> Z > (r[0] + j*dx - ell - t0_var/2) / sig0.
        // E_1[1 / Lambda_0; Z > a] = Phi(-(a + sig0)).
        for (int j = 0; j <= kL; ++j) {
            if (mass[j] <= 0.0) {
                continue;
            }
            const double log_k0 = r[0] + (static_cast<double>(j) * dx);
            const double a_cut  = (log_k0 - ell - (0.5 * t0_var)) / sig0;
            pd_val += mass[j] * normal_cdf(-a_cut);
            e_t += mass[j] * std::exp(std::min(log_k0, 700.0)) *
                   normal_cdf(-(a_cut + sig0));
        }
        return {pd_val, c0 + e_t};
    };

    // Find ell_pin via bisection on F_T(exp(ell)) = min_pd.
    double lo = -100.0;
    double hi = 200.0;
    while (eval_ell(lo).first > p && lo > -500.0) {
        lo -= 50.0;
    }
    while (eval_ell(hi).first < p && hi < 500.0) {
        hi += 50.0;
    }
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        (eval_ell(mid).first < p ? lo : hi) = mid;
    }
    double ell = 0.5 * (lo + hi);

    if (prob.pd_policy == PdPolicy::kFree) {
        // Free mode: find ell_0 solving E_1[(exp(ell_0) - T)_+] = c0, take max(ell_pin, ell_0).
        double flo = ell;
        double fhi = ell + 200.0;
        auto surplus = [&](double e) {
            const auto [pd_v, c_v] = eval_ell(e);
            return (std::exp(std::min(e, 700.0)) * pd_v) - (c_v - c0);
        };
        if (surplus(flo) < c0) {
            while (surplus(fhi) < c0 && fhi < 600.0) {
                fhi += 50.0;
            }
            for (int it = 0; it < 80; ++it) {
                const double mid = 0.5 * (flo + fhi);
                (surplus(mid) < c0 ? flo : fhi) = mid;
            }
            ell = 0.5 * (flo + fhi);
        }
    }

    const auto [opt_pd, opt_c] = eval_ell(ell);

    // Exact scalar optimal threshold: gamma_s^Y = d_s/2 + (r_s - ell)/d_s
    std::vector<float> gamma(m, kNoCut);
    for (SizeType s = 0; s < r.size(); ++s) {
        gamma[s] = static_cast<float>((0.5 * d[s]) + ((r[s] - ell) / d[s]));
    }

    SolverResult out;
    out.solver_name  = "dp1d";
    out.search_thresholds = gamma;
    out.thresholds   = std::move(gamma);
    out.claimed_c    = opt_c;
    out.claimed_pd   = opt_pd;
    out.claimed_cost = opt_pd > 0.0 ? (opt_c / opt_pd)
                                    : std::numeric_limits<double>::max();
    out.delivery     = Delivery::kMet;
    if (!r.empty()) {
        out.diagnostics.emplace_back("ell", ell);
    }
    out.diagnostics.emplace_back("gaussian_lower_bound",
                                 gaussian_lower_bound(prob, delta));
    if (config.transfer_to_max) {
        transfer_to_max(engine, config, std::clamp(opt_pd, p, 0.995), kL, kQ,
                        out);
    }
    out.telemetry          = engine.telemetry();
    out.telemetry.solve_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    // Not part of the solve: the populations of the schedule in the engine's
    // own score. The transferred schedule is also costed there.
    out.eval_states =
        engine.evaluate_schedule(out.thresholds, kReportNoise,
                                 rng::derive_seed(prob.seed, kNoiseReport),
                                 /*h0_only=*/true);
    out.peak_n = peak_population(out.eval_states);
    if (config.transfer_to_max) {
        out.claimed_c    = total_cost(out.eval_states.back(), w);
        out.claimed_cost = out.claimed_pd > 0.0
                               ? out.claimed_c / out.claimed_pd
                               : std::numeric_limits<double>::max();
    }
    return out;
}

} // namespace dts
