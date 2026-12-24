#include "dts/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "dts/keyed_rng.hpp"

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
    const auto t0    = std::chrono::steady_clock::now();
    const auto& prob = engine.problem();
    const auto& bp   = prob.branching_pattern;
    const SizeType m = bp.size();
    const double w   = static_cast<double>(prob.w_terminal);
    const double p   = static_cast<double>(prob.min_pd);

    const int kL = static_cast<int>(std::max<SizeType>(16, config.grid_l));
    const int kQ = static_cast<int>(std::max<SizeType>(16, config.quad_q));
    const double dx = config.log_span / static_cast<double>(kL);

    // Per-segment signal drift delta: snr_final / sqrt(M + 1)
    const double delta = static_cast<double>(prob.snr_final) /
                         std::sqrt(static_cast<double>(m + 1));
    std::vector<double> d(m);
    for (SizeType s = 0; s < m; ++s) {
        d[s] = delta * std::sqrt(static_cast<double>(s + 2));
    }

    // Build geometric grid G_j = exp(j * dx) and Gaussian quadrature nodes.
    std::vector<double> G(kL + 1);
    for (int j = 0; j <= kL; ++j) {
        G[j] = std::exp(dx * static_cast<double>(j));
    }
    std::vector<double> z_q(kQ), om_q(kQ);
    double w_sum = 0.0;
    for (int i = 0; i < kQ; ++i) {
        z_q[i]  = -7.0 + (14.0 * (static_cast<double>(i) + 0.5) /
                          static_cast<double>(kQ));
        om_q[i] = std::exp(-0.5 * z_q[i] * z_q[i]);
        w_sum += om_q[i];
    }
    for (double& om : om_q) {
        om /= w_sum;
    }

    // Backward distributional recursion (dts-report.tex §03 & §07)
    std::vector<double> r(m, 0.0);
    std::vector<uint8_t> has_r(m, 0U);
    std::vector<double> mass(kL + 1, 0.0);
    std::vector<double> next_mass(kL + 1, 0.0);
    std::vector<double> U(kL + 1, 0.0);
    std::vector<double> W(kL + 1, 0.0);
    std::vector<double> t_pts(kQ, 0.0);

    double log_a_cumul = 0.0;
    for (SizeType s = 0; s < m; ++s) {
        log_a_cumul += std::log(std::max(static_cast<double>(bp[s]), 1e-12));
    }
    mass[0] = 1.0;
    if (w > 0.0) {
        r[m - 1]     = log_a_cumul + std::log(w);
        has_r[m - 1] = 1U;
    }

    for (SizeType s = m - 1; s-- > 0;) {
        const double log_b_next =
            std::log(std::max(static_cast<double>(bp[s + 1]), 1e-12));
        if (has_r[s + 1] == 0U) {
            r[s]     = log_a_cumul;
            has_r[s] = 1U;
            log_a_cumul -= log_b_next;
            continue;
        }
        const double dt  = std::max(0.0, (d[s + 1] * d[s + 1]) - (d[s] * d[s]));
        const double sig = std::sqrt(dt);
        double t_max     = std::numeric_limits<double>::lowest();
        for (int i = 0; i < kQ; ++i) {
            t_pts[i] = sig * z_q[i];
            t_max    = std::max(t_max, t_pts[i]);
        }
        double sw = 0.0;
        for (int i = 0; i < kQ; ++i) {
            sw += std::exp(t_pts[i] - t_max) * om_q[i];
        }
        const double shift = t_max + std::log(sw);

        double m_acc = 0.0;
        double w_acc = 0.0;
        for (int j = 0; j <= kL; ++j) {
            m_acc += mass[j];
            w_acc += mass[j] * G[j];
            U[j] = m_acc;
            W[j] = w_acc;
        }
        const double a = std::exp(std::min(log_a_cumul - r[s + 1], 500.0));
        double y       = std::log(a + w_acc);
        for (int it = 0; it < 32; ++it) {
            double f_sum = 0.0;
            double d_sum = 0.0;
            for (int i = 0; i < kQ; ++i) {
                const int j = std::min(
                    kL, static_cast<int>(std::floor((y - t_pts[i] + shift) / dx)));
                if (j >= 0) {
                    f_sum += om_q[i] * U[j];
                    d_sum += om_q[i] * W[j] * std::exp(t_pts[i] - shift);
                }
            }
            if (f_sum <= 1e-300) {
                break;
            }
            const double z = std::log((a + d_sum) / f_sum);
            if (std::abs(y - z) < 1e-10) {
                y = z;
                break;
            }
            y = z;
        }
        r[s]     = r[s + 1] + y;
        has_r[s] = 1U;

        std::ranges::fill(next_mass, 0.0);
        const double expm1_dx = std::expm1(dx);
        for (int i = 0; i < kQ; ++i) {
            const double u   = (t_pts[i] - shift - y) / dx;
            const int k      = static_cast<int>(std::floor(u));
            const double f   = std::expm1((u - static_cast<double>(k)) * dx) / expm1_dx;
            const double c0  = om_q[i] * (1.0 - f);
            const double c1  = om_q[i] * f;
            const int start  = std::clamp(-k, 0, kL + 1);
            const int finish = std::clamp(kL - k, 0, kL + 1);
            if (start > 0) {
                double head = 0.0;
                for (int j = 0; j < start; ++j) {
                    head += mass[j];
                }
                next_mass[0] += om_q[i] * head;
            }
            for (int j = start; j < finish; ++j) {
                next_mass[j + k] += mass[j] * c0;
                next_mass[j + k + 1] += mass[j] * c1;
            }
            if (finish <= kL) {
                double tail = 0.0;
                for (int j = finish; j <= kL; ++j) {
                    tail += mass[j];
                }
                next_mass[kL] += om_q[i] * tail;
            }
        }
        mass.swap(next_mass);
        log_a_cumul -= log_b_next;
    }

    // Form distribution of log T = log(K_0 / Lambda_0) under H1:
    //   log Lambda_0 ~ N(+d_0^2 / 2, d_0^2), so -log Lambda_0 ~ N(-d_0^2/2, d_0^2).
    // Compute exact (Pd(ell), C(ell)) directly by integrating over (j, i).
    const double c0 = 1.0 + static_cast<double>(bp[0]);
    const double t0_var = d[0] * d[0];
    const double sig0   = d[0];
    // Evaluate F_T(lambda) and E_1[T * 1_{T < lambda}] for any log-lambda = ell.
    auto eval_ell = [&](double ell) -> std::pair<double, double> {
        double pd_val = 0.0;
        double e_t    = 0.0;
        // For each K_0 = exp(r[0] + j*dx), T = K_0 / Lambda_0 < exp(ell)
        // <=> log Lambda_0 > r[0] + j*dx - ell
        // <=> (d_0 * Z + d_0^2/2) > r[0] + j*dx - ell  (Z ~ N(0, 1))
        // <=> Z > (r[0] + j*dx - ell - t0_var/2) / sig0.
        // And E_1[1/Lambda_0 * 1_{Z > a}] = exp(0) * Phi(-a - sig0) = Phi(sig0*(-?)...)
        // Let's verify: E[exp(-sig0*Z - t0_var/2) * 1_{Z > a}]
        //   = integral_a^inf (1/sqrt(2pi)) exp(-(z + sig0)^2 / 2) dz
        //   = 1 - Phi(a + sig0) = Phi(-(a + sig0)).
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

    std::vector<float> gamma(m);
    for (SizeType s = 0; s < m; ++s) {
        if (has_r[s] == 0U) {
            gamma[s] = -10.0F;
        } else {
            // Exact scalar optimal threshold: gamma_s^Y = d_s/2 + (r_s - ell)/d_s
            gamma[s] = static_cast<float>((0.5 * d[s]) + ((r[s] - ell) / d[s]));
        }
    }

    SolverResult out;
    out.solver_name  = "dp1d";
    out.thresholds   = std::move(gamma);
    out.claimed_c    = opt_c;
    out.claimed_pd   = opt_pd;
    out.claimed_cost = opt_pd > 0.0 ? (opt_c / opt_pd)
                                    : std::numeric_limits<double>::max();
    out.delivery     = Delivery::kMet;
    out.diagnostics.emplace_back("ell", ell);
    out.diagnostics.emplace_back("gaussian_lower_bound",
                                 gaussian_lower_bound(prob, delta));
    const auto t1 = std::chrono::steady_clock::now();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace dts
