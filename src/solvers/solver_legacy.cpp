#include "dts/solver.hpp"
#include "solvers/grid_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

namespace dts {

/// Historical "legacy" mode: one independent Monte Carlo simulation
/// (H0 + H1) per (parent cell -> target threshold) transition.
SolverResult solve_legacy(const BankEngine& engine, const GridConfig& config) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.reset_telemetry();

    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    const SizeType nbins   = engine.nbins();
    const SizeType nt      = config.ntrials;
    const int nthreads     = std::max(config.nthreads, 1);
    const double w_term    = static_cast<double>(prob.w_terminal);
    // Which of two states of a cell to keep. The last stage also pays for its
    // survivors.
    const auto cheaper = [&](const StageState& a, const StageState& b,
                             SizeType istage) {
        return istage + 1 == nstages ? solvers::terminal_rank(a, w_term) <
                                           solvers::terminal_rank(b, w_term)
                                     : a.cost < b.cost;
    };

    solvers::CpuFoldSim sim(engine);

    const auto probs      = solvers::compute_probs(config.nprobs, config.prob_min);
    const SizeType nprobs = probs.size();
    const auto thresholds =
        solvers::compute_thresholds(0.0F, prob.snr_final, config.nthresholds);
    const SizeType nthr = thresholds.size();

    const auto guess = solvers::guess_scheme(
        nstages, prob.snr_final, prob.branching_pattern, config.trials_start);
    const auto beam =
        solvers::centred_beam(guess, config.beam_width, prob.snr_final);

    const SizeType plane = nthr * nprobs;
    std::vector<StageState> states(nstages * plane);

    struct CellFolds {
        std::vector<float> h0;
        SizeType h0_n{0};
        std::vector<float> h1;
        SizeType h1_n{0};
    };
    std::vector<CellFolds> cur_f(plane);
    std::vector<CellFolds> nxt_f(plane);

    std::vector<float> init_h0, init_h1;
    sim.init_folds(init_h0, nt, false, prob.seed, 30U, 0U);
    sim.init_folds(init_h1, nt, true, prob.seed, 30U, 1U);

    const StageState s_init = StageState::initial();
    const auto nt_f         = static_cast<float>(nt);

    for (SizeType istage = 0; istage < nstages; ++istage) {
        const auto cur_t_idx =
            solvers::beam_indices(thresholds, beam.lo[istage], beam.hi[istage]);
        const float branch_m = prob.branching_pattern[istage];

        if (istage == 0) {
            for (const SizeType ith : cur_t_idx) {
                const float thr = thresholds[ith];
                std::vector<float> g0, s0, g1, s1;
                sim.advance_and_score(init_h0, nt, g0, s0, nt, 0, false,
                                      prob.seed, 32U, 0U,
                                      static_cast<uint32_t>(ith), nthreads);
                sim.advance_and_score(init_h1, nt, g1, s1, nt, 0, true,
                                      prob.seed, 34U, 0U,
                                      static_cast<uint32_t>(ith), nthreads);
                SizeType c0 = 0, c1 = 0;
                std::vector<float> k0, k1;
                for (SizeType t = 0; t < nt; ++t) {
                    if (s0[t] > thr) {
                        k0.insert(k0.end(),
                                  g0.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                                  g0.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                        ++c0;
                    }
                    if (s1[t] > thr) {
                        k1.insert(k1.end(),
                                  g1.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                                  g1.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                        ++c1;
                    }
                }
                if (c1 == 0) {
                    continue;
                }
                const float p0 = static_cast<float>(c0) / nt_f;
                const float p1 = static_cast<float>(c1) / nt_f;
                const IndexType ip = solvers::find_lower_bin_index(probs, p1);
                if (ip < 0) {
                    continue;
                }
                const SizeType cell = (ith * nprobs) + static_cast<SizeType>(ip);
                states[cell]        = s_init.gen_next(thr, p0, p1, branch_m);
                cur_f[cell] = CellFolds{std::move(k0), c0, std::move(k1), c1};
            }
            continue;
        }

        // Build explicit list of (parent_cell, target_ith) transitions
        struct TransItem {
            SizeType parent_cell;
            SizeType ith;
        };
        std::vector<TransItem> items;
        const SizeType prev_base = (istage - 1) * plane;
        for (SizeType c = 0; c < plane; ++c) {
            if (!states[prev_base + c].is_empty && cur_f[c].h1_n > 0) {
                const SizeType jth = c / nprobs;
                const auto neigh = solvers::find_neighbouring_indices(
                    cur_t_idx, jth, config.thres_neigh);
                for (const SizeType ith : neigh) {
                    items.push_back({c, ith});
                }
            }
        }
        if (items.empty()) {
            break;
        }

        struct TransRes {
            StageState st;
            CellFolds folds;
            IndexType ip{-1};
            bool valid{false};
        };
        std::vector<TransRes> results(items.size());

#if DTS_HAS_OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
#endif
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(items.size());
             ++ii) {
            const auto& it      = items[static_cast<SizeType>(ii)];
            const auto& prev_st = states[prev_base + it.parent_cell];
            const auto& pop     = cur_f[it.parent_cell];
            const float thr     = thresholds[it.ith];
            auto& res           = results[static_cast<SizeType>(ii)];

            std::vector<float> g0, s0, g1, s1;
            SizeType c0 = 0, c1 = 0;
            if (pop.h0_n > 0) {
                sim.advance_and_score(pop.h0, pop.h0_n, g0, s0, nt, istage,
                                      false, prob.seed, 32U,
                                      static_cast<uint32_t>(it.parent_cell),
                                      static_cast<uint32_t>(it.ith), 1);
                for (SizeType t = 0; t < nt; ++t) {
                    c0 += (s0[t] > thr) ? 1 : 0;
                }
            }
            sim.advance_and_score(pop.h1, pop.h1_n, g1, s1, nt, istage, true,
                                  prob.seed, 34U,
                                  static_cast<uint32_t>(it.parent_cell),
                                  static_cast<uint32_t>(it.ith), 1);
            for (SizeType t = 0; t < nt; ++t) {
                c1 += (s1[t] > thr) ? 1 : 0;
            }
            if (c1 == 0) {
                continue;
            }
            const float p0 = static_cast<float>(c0) / nt_f;
            const float p1 = static_cast<float>(c1) / nt_f;
            const StageState cand = prev_st.gen_next(thr, p0, p1, branch_m);
            const IndexType ip =
                solvers::find_lower_bin_index(probs, cand.success_h1_cumul);
            if (ip < 0) {
                continue;
            }
            res.st    = cand;
            res.ip    = ip;
            res.valid = true;
            if (istage + 1 < nstages) {
                if (pop.h0_n > 0 && c0 > 0) {
                    res.folds.h0.reserve(c0 * nbins);
                    for (SizeType t = 0; t < nt; ++t) {
                        if (s0[t] > thr) {
                            res.folds.h0.insert(
                                res.folds.h0.end(),
                                g0.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                                g0.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                        }
                    }
                    res.folds.h0_n = c0;
                }
                res.folds.h1.reserve(c1 * nbins);
                for (SizeType t = 0; t < nt; ++t) {
                    if (s1[t] > thr) {
                        res.folds.h1.insert(
                            res.folds.h1.end(),
                            g1.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                            g1.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                    }
                }
                res.folds.h1_n = c1;
            }
        }

        const SizeType cur_base = istage * plane;
        for (auto& c : nxt_f) {
            c = CellFolds{};
        }
        for (SizeType ii = 0; ii < items.size(); ++ii) {
            if (!results[ii].valid) {
                continue;
            }
            const SizeType dst =
                (items[ii].ith * nprobs) + static_cast<SizeType>(results[ii].ip);
            auto& dst_st = states[cur_base + dst];
            if (dst_st.is_empty || cheaper(results[ii].st, dst_st, istage)) {
                dst_st     = results[ii].st;
                nxt_f[dst] = std::move(results[ii].folds);
            }
        }
        cur_f.swap(nxt_f);
    }

    SolverResult out;
    out.solver_name     = "legacy";
    const SizeType best = solvers::best_terminal_cell(
        states, nstages, nthr, nprobs, prob.min_pd, w_term);
    if (best == std::numeric_limits<SizeType>::max()) {
        out.delivery = Delivery::kNoPath;
    } else {
        out.thresholds = solvers::backtrack_path(
            states, thresholds, probs, nstages, nthr, nprobs, best);
        out.search_thresholds = out.thresholds;
        out.eval_states = solvers::backtrack_states(
            states, thresholds, probs, nstages, nthr, nprobs, best);
        out.peak_n = peak_population(out.eval_states);
        const auto& term      = states[((nstages - 1) * plane) + best];
        out.claimed_c         = total_cost(term, w_term);
        out.claimed_pd        = static_cast<double>(term.success_h1_cumul);
        out.claimed_cost =
            out.claimed_pd > 0.0 ? out.claimed_c / out.claimed_pd
                                 : std::numeric_limits<double>::max();
        out.delivery = Delivery::kMet;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.telemetry = engine.telemetry();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace dts
