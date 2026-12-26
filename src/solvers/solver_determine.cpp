#include "dts/solver.hpp"
#include "solvers/grid_common.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dts {

/// Walks forward, setting each stage's threshold to the (1 - survive_probs[s])
/// quantile of the surviving H1 scores.
SolverResult solve_determine(const BankEngine& engine,
                             std::span<const float> survive_probs,
                             SizeType ntrials) {
    engine.reset_telemetry();
    const auto t0    = std::chrono::steady_clock::now();
    const auto& prob = engine.problem();
    const SizeType m = engine.nstages();
    if (survive_probs.size() != m) {
        throw std::invalid_argument(
            "solve_determine: survive_probs length must equal nstages");
    }
    const SizeType nbins = engine.nbins();
    solvers::CpuFoldSim sim(engine);

    std::vector<float> f0, f1;
    sim.init_folds(f0, ntrials, false, prob.seed, 40U, 0U);
    sim.init_folds(f1, ntrials, true, prob.seed, 40U, 1U);
    SizeType n0 = ntrials;
    SizeType n1 = ntrials;

    std::vector<StageState> states(m);
    std::vector<float> thresholds(m, 0.0F);
    StageState prev     = StageState::initial();
    const auto nt_f     = static_cast<float>(ntrials);

    for (SizeType s = 0; s < m; ++s) {
        if (n1 == 0) {
            break;
        }
        std::vector<float> g0, sc0, g1, sc1;
        if (n0 > 0) {
            sim.advance_and_score(f0, n0, g0, sc0, ntrials, s, false, prob.seed,
                                  42U, 0U, 0U, 1);
        }
        sim.advance_and_score(f1, n1, g1, sc1, ntrials, s, true, prob.seed, 44U,
                              0U, 1U, 1);

        std::vector<float> sorted_h1 = sc1;
        std::ranges::sort(sorted_h1);
        const float p_surv = std::clamp(survive_probs[s], 0.0F, 1.0F);
        const auto q_idx   = std::min(
            ntrials - 1,
            static_cast<SizeType>((1.0F - p_surv) * static_cast<float>(ntrials)));
        const float thr = sorted_h1[q_idx];
        thresholds[s]   = thr;

        SizeType c0 = 0, c1 = 0;
        std::vector<float> k0, k1;
        if (n0 > 0) {
            for (SizeType t = 0; t < ntrials; ++t) {
                if (sc0[t] > thr) {
                    k0.insert(k0.end(),
                              g0.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                              g0.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                    ++c0;
                }
            }
        }
        for (SizeType t = 0; t < ntrials; ++t) {
            if (sc1[t] > thr) {
                k1.insert(k1.end(),
                          g1.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                          g1.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                ++c1;
            }
        }

        const float p0 = static_cast<float>(c0) / nt_f;
        const float p1 = static_cast<float>(c1) / nt_f;
        StageState cur = prev.gen_next(thr, p0, p1, prob.branching_pattern[s]);
        states[s]      = cur;
        prev           = cur;

        f0 = std::move(k0);
        n0 = c0;
        f1 = std::move(k1);
        n1 = c1;
    }

    SolverResult out;
    out.solver_name       = "determine_scheme";
    if (n1 == 0) {
        // The requested survival fractions left no signal trial: there is no
        // schedule to report.
        out.delivery           = Delivery::kNoPath;
        out.claimed_c          = std::numeric_limits<double>::max();
        out.claimed_cost       = std::numeric_limits<double>::max();
        out.telemetry.solve_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
        return out;
    }
    out.thresholds        = std::move(thresholds);
    out.search_thresholds = out.thresholds;
    out.eval_states       = std::move(states);
    out.peak_n            = peak_population(out.eval_states);
    out.claimed_c         = total_cost(out.eval_states.back(), prob.w_terminal);
    out.claimed_pd        = static_cast<double>(out.eval_states.back().success_h1_cumul);
    out.claimed_cost =
        out.claimed_pd > 0.0 ? out.claimed_c / out.claimed_pd
                             : std::numeric_limits<double>::max();
    out.delivery = Delivery::kMet;
    const auto t1 = std::chrono::steady_clock::now();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace dts
