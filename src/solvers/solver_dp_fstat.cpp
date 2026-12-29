#include "dts/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

constexpr uint64_t kNoiseReport = 0xDF570001ULL;
constexpr SizeType kReportNoise = SizeType{1} << 15U;

/// Cells per unit of the score, at least, and per standard deviation of the
/// change of a stage. Sums over cells of smooth densities converge fast.
constexpr double kCellsPerUnit   = 25.0;
constexpr double kCellsPerChange = 2.5;
/// Reach of the cells above the signal and of a transition beyond the drift
/// of the signal, in standard deviations.
constexpr double kReach = 8.0;
/// Up to here the likelihood ratios fit in a double.
constexpr double kMaxSnr = 22.0;

/// 2 exp(-z) I_1(z) / z, to 2e-7 (Abramowitz & Stegun 9.8.3 and 9.8.4).
double scaled_bessel(double z) {
    if (z < 3.75) {
        const double t = (z / 3.75) * (z / 3.75);
        const double p =
            0.5 +
            (t *
             (0.87890594 +
              (t * (0.51498869 +
                    (t * (0.15084934 +
                          (t * (0.02658733 +
                                (t * (0.00301532 + (t * 0.00032411)))))))))));
        return 2.0 * std::exp(-z) * p;
    }
    const double t = 3.75 / z;
    const double p =
        0.39894228 +
        (t * (-0.03988024 +
              (t * (-0.00362018 +
                    (t * (0.00163801 +
                          (t * (-0.01031555 +
                                (t * (0.02282967 +
                                      (t * (-0.02895312 +
                                            (t * (0.01787654 +
                                                  (t * -0.00420059)))))))))))))));
    return 2.0 * p / (z * std::sqrt(z));
}

/// Noise transition of one stage: row i holds the probabilities of the cells
/// first[i], first[i] + 1, ... after the stage, for score cell i before it.
struct Transition {
    SizeType width{0};
    std::vector<SizeType> first;
    std::vector<double> probs;
};

/// The score u = |x| / sqrt(n) of a 4D walk x of n segments, on equal cells.
/// In noise u is a Markov chain, and the likelihood ratio of a signal of
/// unknown direction depends on the last u only.
class FstatChain {
public:
    explicit FstatChain(const ThresholdProblem& prob)
        : m_nstages(prob.nstages()),
          m_branching(prob.branching_pattern.begin(),
                      prob.branching_pattern.end()),
          m_w_terminal(prob.w_terminal) {
        const double snr  = prob.snr_final;
        const double nseg = static_cast<double>(m_nstages + 1);
        m_drift           = snr / std::sqrt(nseg);
        const double per_unit =
            std::max(kCellsPerUnit, kCellsPerChange * std::sqrt(nseg));
        m_cell       = 1.0 / per_unit;
        const auto n = static_cast<SizeType>((snr + 2.0 + kReach) * per_unit);
        m_score.resize(n);
        m_first_noise.resize(n);
        m_ratio.resize(n);
        for (SizeType i = 0; i < n; ++i) {
            const double u   = (static_cast<double>(i) + 0.5) * m_cell;
            m_score[i]       = u;
            m_first_noise[i] = 0.5 * u * u * u * std::exp(-0.5 * u * u) * m_cell;
            m_ratio[i] =
                std::exp((snr * u) - (0.5 * snr * snr)) * scaled_bessel(snr * u);
        }
        m_log_cumul.resize(m_nstages);
        double log_acc = 0.0;
        for (SizeType s = 0; s < m_nstages; ++s) {
            log_acc += std::log(m_branching[s]);
            m_log_cumul[s] = log_acc;
        }
        m_steps.resize(m_nstages);
        for (SizeType s = 0; s < m_nstages; ++s) {
            m_steps[s] = make_transition(s);
        }
    }

    struct Path {
        std::vector<double> thresholds;
        double cost{0.0};
        double pd{0.0};
    };

    /// The schedule that minimises C - price * Pd, with its C and Pd.
    [[nodiscard]] Path best(double log_price) const {
        Path out;
        out.thresholds = backward(log_price);
        forward(out);
        return out;
    }

    /// Log prices at which nothing and everything is kept.
    [[nodiscard]] std::pair<double, double> price_range() const {
        double log_lo_charge =
            m_log_cumul.back() +
            (m_w_terminal > 0.0 ? std::log(m_w_terminal) : 0.0);
        if (m_nstages > 1) {
            log_lo_charge = std::max(log_lo_charge, m_log_cumul.back());
        }
        const double lo = log_lo_charge - std::log(m_ratio.back()) - 2.0;

        double log_hi_charge =
            m_log_cumul.back() + std::log(std::max(m_w_terminal, 1.0));
        for (SizeType s = 0; s + 1 < m_nstages; ++s) {
            log_hi_charge = std::max(log_hi_charge, m_log_cumul[s]);
        }
        const double hi =
            log_hi_charge +
            std::log(2.0 * static_cast<double>(m_nstages + 1)) -
            std::log(m_ratio.front());
        return {lo, hi};
    }

private:
    [[nodiscard]] Transition make_transition(SizeType stage) const {
        const double t0    = static_cast<double>(stage + 1);
        const double t1    = t0 + 1.0;
        const SizeType n   = m_score.size();
        const double reach = (kReach + m_drift) / std::sqrt(t1) / m_cell;
        Transition tr;
        tr.width = std::min(n, (2 * static_cast<SizeType>(std::ceil(reach))) + 1);
        tr.first.resize(n);
        tr.probs.resize(n * tr.width);
        for (SizeType i = 0; i < n; ++i) {
            const double from = m_score[i] * std::sqrt(t0);
            const double low =
                std::max(0.0, (from / std::sqrt(t1) / m_cell) - reach);
            tr.first[i] = std::min(static_cast<SizeType>(low), n - tr.width);
            double* row = tr.probs.data() + (i * tr.width);
            for (SizeType k = 0; k < tr.width; ++k) {
                // Length |x + z| after a segment z of unit noise.
                const double to = m_score[tr.first[i] + k] * std::sqrt(t1);
                row[k]          = 0.5 * to * to * to *
                         std::exp(-0.5 * (to - from) * (to - from)) *
                         scaled_bessel(from * to) * std::sqrt(t1) * m_cell;
            }
        }
        return tr;
    }

    /// Normalized worth hat_W_s = (A_s / lambda) * W_s from the last stage to
    /// the first, where A_s = prod_{j<=s} B_j. Scaling by A_s / lambda keeps
    /// max(hat_W_s, 0) <= max(m_ratio) at every stage without overflow. A
    /// threshold lies where the worth is 0.
    [[nodiscard]] std::vector<double> backward(double log_price) const {
        const SizeType n = m_score.size();
        const double log_cap = std::log(m_ratio.back()) + 4.0;
        const double term_charge =
            m_w_terminal > 0.0
                ? std::exp(std::min(m_log_cumul.back() + std::log(m_w_terminal) -
                                        log_price,
                                    log_cap))
                : 0.0;
        std::vector<double> gamma(m_nstages);
        std::vector<double> worth(n);
        std::vector<double> before(n);
        for (SizeType i = 0; i < n; ++i) {
            worth[i] = m_ratio[i] - term_charge;
        }
        for (SizeType s = m_nstages; s-- > 0;) {
            const auto it = std::ranges::find_if(
                worth, [](double w) { return w > 0.0; });
            const auto i = static_cast<SizeType>(it - worth.begin());
            if (i == 0 || i == n) {
                gamma[s] = static_cast<double>(i) * m_cell;
            } else {
                gamma[s] = m_score[i] -
                           (m_cell * worth[i] / (worth[i] - worth[i - 1]));
            }
            if (s == 0) {
                break;
            }
            std::fill(worth.begin(), it, 0.0);
            const double stage_charge =
                std::exp(std::min(m_log_cumul[s] - log_price, log_cap));
            const auto& tr = m_steps[s];
            for (SizeType j = 0; j < n; ++j) {
                const double* p = tr.probs.data() + (j * tr.width);
                const double* w = worth.data() + tr.first[j];
                double mean     = 0.0;
                for (SizeType k = 0; k < tr.width; ++k) {
                    mean += p[k] * w[k];
                }
                before[j] = mean - stage_charge;
            }
            worth.swap(before);
        }
        return gamma;
    }

    /// C and Pd of a schedule, propagating unit-mass noise densities and
    /// tracking log survival probability separately to avoid overflow on deep
    /// trees.
    void forward(Path& path) const {
        const SizeType n          = m_score.size();
        std::vector<double> noise = m_first_noise;
        std::vector<double> after(n);
        double log_prob = 0.0;
        double nodes    = 1.0;
        path.cost       = 1.0;
        for (SizeType s = 0; s < m_nstages; ++s) {
            path.cost += nodes * m_branching[s];
            std::ranges::fill(after, 0.0);
            const auto& tr = m_steps[s];
            for (SizeType i = 0; i < n; ++i) {
                const double a  = noise[i];
                const double* p = tr.probs.data() + (i * tr.width);
                double* to      = after.data() + tr.first[i];
                for (SizeType k = 0; k < tr.width; ++k) {
                    to[k] += a * p[k];
                }
            }
            noise.swap(after);
            // The part of every cell above the threshold.
            const double edge = path.thresholds[s] / m_cell;
            for (SizeType i = 0; i < n; ++i) {
                noise[i] *= std::clamp(static_cast<double>(i + 1) - edge, 0.0, 1.0);
            }
            const double surv = std::accumulate(noise.begin(), noise.end(), 0.0);
            if (surv <= 0.0) {
                nodes   = 0.0;
                path.pd = 0.0;
                return;
            }
            const double inv_surv = 1.0 / surv;
            for (double& v : noise) {
                v *= inv_surv;
            }
            log_prob += std::log(surv);
            nodes = std::exp(log_prob + m_log_cumul[s]);
        }
        path.cost += m_w_terminal * nodes;
        const double dot =
            std::inner_product(noise.begin(), noise.end(), m_ratio.begin(), 0.0);
        path.pd = dot > 0.0 ? std::exp(log_prob + std::log(dot)) : 0.0;
    }

    SizeType m_nstages;
    std::vector<double> m_branching;
    double m_w_terminal;
    double m_drift{0.0}; ///< of the signal per segment, in noise units
    double m_cell{0.0};
    std::vector<double> m_log_cumul;
    std::vector<double> m_score;
    std::vector<double> m_first_noise;
    std::vector<double> m_ratio;
    std::vector<Transition> m_steps;
};

} // namespace

SolverResult solve_dp_fstat(const BankEngine& engine) {
    const auto& prob = engine.problem();
    if (prob.score_mode != ScoreMode::kFstat) {
        throw std::invalid_argument(
            "solve_dp_fstat: requires score_mode 'fstat'");
    }
    if (static_cast<double>(prob.snr_final) > kMaxSnr) {
        throw std::invalid_argument("solve_dp_fstat: snr_final must be <= 22");
    }
    engine.reset_telemetry();
    const auto t0 = std::chrono::steady_clock::now();
    const FstatChain chain(prob);
    const auto target = static_cast<double>(prob.min_pd);
    int evaluations   = 0;

    // Pd rises with the price: bracket it, then regula falsi (Illinois) on
    // the logits, which are close to linear in the log price.
    const auto logit = [](double p) {
        const double q = std::clamp(p, 1e-15, 1.0 - 1e-15);
        return std::log(q / (1.0 - q));
    };
    double log_price = 0.0;
    FstatChain::Path path;
    if (prob.nstages() == 1 && static_cast<double>(prob.w_terminal) == 0.0) {
        // One free stage: nothing is cut and every trial passes.
        path.thresholds = {0.0};
        path.cost       = 1.0 + static_cast<double>(prob.branching_pattern[0]);
        path.pd         = 1.0;
    } else {
        auto [lo, hi] = chain.price_range();
        auto p_lo     = chain.best(lo);
        ++evaluations;
        while (p_lo.pd > target && lo > -2000.0) {
            lo -= 50.0;
            p_lo = chain.best(lo);
            ++evaluations;
        }
        auto p_hi = chain.best(hi);
        ++evaluations;
        while (p_hi.pd < target && hi < 2000.0) {
            hi += 50.0;
            p_hi = chain.best(hi);
            ++evaluations;
        }
        double f_lo = logit(p_lo.pd) - logit(target);
        double f_hi = logit(p_hi.pd) - logit(target);
        int side    = 0;
        for (int it = 0; it < 100; ++it) {
            // Halve while an end is still saturated.
            const bool saturated =
                std::abs(f_lo) > 12.0 || std::abs(f_hi) > 12.0;
            log_price = saturated ? 0.5 * (lo + hi)
                                  : ((lo * f_hi) - (hi * f_lo)) / (f_hi - f_lo);
            path      = chain.best(log_price);
            ++evaluations;
            const double f = logit(path.pd) - logit(target);
            if (std::abs(path.pd - target) < 1e-6 * target || hi - lo < 1e-9) {
                break;
            }
            if (f < 0.0) {
                lo   = log_price;
                f_lo = f;
                if (side == -1) {
                    f_hi *= 0.5;
                }
                side = -1;
            } else {
                hi   = log_price;
                f_hi = f;
                if (side == 1) {
                    f_lo *= 0.5;
                }
                side = 1;
            }
        }
        if (prob.pd_policy == PdPolicy::kFree && path.pd > 0.0) {
            // The least C / Pd is where the price equals it (Dinkelbach). At a
            // price already above it, Pd = min_pd binds.
            double ratio = std::log(path.cost / path.pd);
            if (ratio > log_price) {
                for (int it = 0; it < 50 && std::abs(ratio - log_price) > 1e-9;
                     ++it) {
                    log_price = ratio;
                    path      = chain.best(log_price);
                    ratio     = std::log(path.cost / path.pd);
                    ++evaluations;
                }
            }
        }
    }

    SolverResult out;
    out.solver_name = "dp_fstat";
    out.thresholds.assign(path.thresholds.begin(), path.thresholds.end());
    out.search_thresholds = out.thresholds;
    out.claimed_c         = path.cost;
    out.claimed_pd        = path.pd;
    out.claimed_cost      = path.pd > 0.0 ? path.cost / path.pd
                                          : std::numeric_limits<double>::max();
    out.delivery          = path.pd >= 0.999 * target ? Delivery::kMet
                                                      : Delivery::kShort;
    out.diagnostics.emplace_back("log_price", log_price);
    out.diagnostics.emplace_back("evaluations", evaluations);
    out.telemetry          = engine.telemetry();
    out.telemetry.solve_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    // Not part of the solve: the populations of the schedule on noise trials.
    out.eval_states =
        engine.evaluate_schedule(out.thresholds, kReportNoise,
                                 rng::derive_seed(prob.seed, kNoiseReport),
                                 /*h0_only=*/true);
    out.peak_n = peak_population(out.eval_states);
    return out;
}

} // namespace dts
