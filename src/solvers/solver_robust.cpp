#include "dts/solver.hpp"
#include "solvers/grid_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

std::vector<SizeType> refinement_blocks(std::span<const float> branching,
                                        SizeType max_blocks = 4) {
    const SizeType m       = branching.size();
    const SizeType nblocks = std::min(max_blocks, m);
    std::vector<double> prefix(m);
    double total = 0.0;
    for (SizeType s = 0; s < m; ++s) {
        total += std::log(std::max(1.0, static_cast<double>(branching[s])));
        prefix[s] = total;
    }
    std::vector<SizeType> cuts{0};
    for (SizeType k = 1; k < nblocks; ++k) {
        const SizeType cut =
            total > 0.0
                ? static_cast<SizeType>(
                      std::ranges::lower_bound(
                          prefix, total * static_cast<double>(k) /
                                      static_cast<double>(nblocks)) -
                      prefix.begin())
                : k * m / nblocks;
        if (cut > cuts.back() && cut < m) {
            cuts.push_back(cut);
        }
    }
    cuts.push_back(m);
    return cuts;
}

} // namespace

SolverResult solve_robust(const BankEngine& engine, const GridConfig& config) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.reset_telemetry();
    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    const double w_term    = static_cast<double>(prob.w_terminal);
    const double p         = static_cast<double>(prob.min_pd);

    // Pass 1: standard shared DP
    auto pass1 = solvers::run_shared_pass(engine, config, nullptr, prob.seed);
    if (pass1.best_path.empty()) {
        SolverResult out;
        out.solver_name = "robust";
        out.delivery    = Delivery::kNoPath;
        out.telemetry.solve_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count();
        return out;
    }

    // Pass 2: recenter guided beam around pass 1 best path + cost-to-go ranking
    const auto ctg = solvers::cost_to_go_scheme(
        pass1.states, pass1.thresholds, pass1.probs, nstages,
        pass1.thresholds.size(), pass1.probs.size(), 8.0F, 4, w_term);
    auto pass2 = solvers::run_shared_pass(
        engine, config, &pass1.best_path,
        rng::derive_seed(prob.seed, 0x20B05701ULL),
        ctg.empty() ? nullptr : &ctg);
    if (pass2.best_path.empty()) {
        pass2 = std::move(pass1);
    }

    const SizeType nthr   = pass2.thresholds.size();
    const SizeType nprobs = pass2.probs.size();
    const SizeType plane  = nthr * nprobs;
    const SizeType base   = (nstages - 1) * plane;

    // Shortlist up to 4 cheapest terminal cells meeting min_pd
    std::vector<std::pair<double, SizeType>> cells;
    for (SizeType c = 0; c < plane; ++c) {
        const auto& st = pass2.states[base + c];
        if (!st.is_empty && st.success_h1_cumul >= prob.min_pd) {
            cells.emplace_back(solvers::terminal_rank(st, w_term), c);
        }
    }
    std::ranges::sort(cells);
    const SizeType nshort = std::min<SizeType>(4, cells.size());

    const SizeType nbank  = config.solve_nbank;
    const SizeType nnoise = std::min<SizeType>(config.solve_nnoise, 8192);
    const double target =
        std::min(1.0, p + (2.0 * std::sqrt(p * (1.0 - p) /
                                           static_cast<double>(nbank))));
    const auto bank_sel =
        engine.make_signal_bank(nbank, rng::derive_seed(prob.seed, 0xC1800010ULL));
    const uint64_t sel_noise_seed = rng::derive_seed(prob.seed, 0xC1800020ULL);
    const uint64_t cfm_noise_seed = rng::derive_seed(prob.seed, 0xC1800021ULL);

    // Cost and Pd of a schedule on the selection samples.
    const auto measure = [&](const std::vector<float>& sched, uint64_t nseed) {
        const auto st  = engine.evaluate_schedule(sched, nnoise, nseed, true);
        const auto mar = bank_sel->margins(sched);
        const auto cnt =
            std::ranges::count_if(mar, [](float m) { return m > 0.0F; });
        return std::pair{total_cost(st.back(), w_term),
                         static_cast<double>(cnt) / static_cast<double>(nbank)};
    };
    const auto eval_rank = [&](const std::vector<float>& sched,
                               uint64_t nseed) {
        const auto [c, pd] = measure(sched, nseed);
        return pd > 0.0 ? (c / pd) : std::numeric_limits<double>::max();
    };

    std::vector<float> best_path = pass2.best_path;
    solvers::relax_schedule(best_path, *bank_sel, target);
    solvers::tighten_schedule(best_path, *bank_sel);
    double best_rk = eval_rank(best_path, sel_noise_seed);

    for (SizeType i = 0; i < nshort; ++i) {
        auto cand = solvers::backtrack_path(pass2.states, pass2.thresholds,
                                            pass2.probs, nstages, nthr, nprobs,
                                            cells[i].second);
        if (cand.empty()) {
            continue;
        }
        solvers::relax_schedule(cand, *bank_sel, target);
        solvers::tighten_schedule(cand, *bank_sel);
        const double rk = eval_rank(cand, sel_noise_seed);
        if (rk < best_rk) {
            best_rk   = rk;
            best_path = std::move(cand);
        }
    }

    // 4-block coordinate refinement (+-2 grid steps, confirmed on fresh noise)
    const float grid_step =
        nthr > 1 ? (pass2.thresholds[1] - pass2.thresholds[0]) : 0.1F;
    const float delta = 2.0F * grid_step;
    const auto cuts   = refinement_blocks(prob.branching_pattern, 4);
    SizeType ref_moves = 0;

    for (SizeType b = 0; b + 1 < cuts.size(); ++b) {
        for (float dir : {+1.0F, -1.0F}) {
            auto prop = best_path;
            for (SizeType s = cuts[b]; s < cuts[b + 1]; ++s) {
                prop[s] += dir * delta;
            }
            solvers::relax_schedule(prop, *bank_sel, target);
            solvers::tighten_schedule(prop, *bank_sel);
            const double rk_sel = eval_rank(prop, sel_noise_seed);
            if (rk_sel < 0.98 * best_rk) {
                const double rk_cur_c = eval_rank(best_path, cfm_noise_seed);
                const double rk_prp_c = eval_rank(prop, cfm_noise_seed);
                if (rk_prp_c < 0.995 * rk_cur_c) {
                    best_path = std::move(prop);
                    best_rk   = rk_sel;
                    ++ref_moves;
                }
            }
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (!config.run_solve) {
        // The refined search schedule, with its cost and Pd on the samples
        // that chose it.
        const auto st  = engine.evaluate_schedule(best_path, nnoise,
                                                  sel_noise_seed, true);
        const auto mar = bank_sel->margins(best_path);
        const auto cnt =
            std::ranges::count_if(mar, [](float m) { return m > 0.0F; });
        const double c  = total_cost(st.back(), w_term);
        const double pd = static_cast<double>(cnt) / static_cast<double>(nbank);
        SolverResult out;
        out.solver_name       = "robust_raw";
        out.search_thresholds = best_path;
        out.thresholds        = std::move(best_path);
        out.eval_states       = st;
        out.peak_n            = peak_population(out.eval_states);
        out.claimed_c         = c;
        out.claimed_pd        = pd;
        out.claimed_cost =
            pd > 0.0 ? c / pd : std::numeric_limits<double>::max();
        out.telemetry          = engine.telemetry();
        out.telemetry.solve_ms = ms;
        return out;
    }
    const auto& term =
        pass2.states[base + (cells.empty() ? pass2.best_cell : cells[0].second)];
    auto res = solvers::finalize_grid_solution(
        engine, "robust", std::move(best_path), total_cost(term, w_term),
        static_cast<double>(term.success_h1_cumul), config.solve_nbank,
        config.solve_nnoise, ms);
    res.diagnostics.emplace_back("robust_refinement_moves",
                                 static_cast<double>(ref_moves));
    return res;
}

} // namespace dts
