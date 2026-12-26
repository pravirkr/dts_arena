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

#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

struct ImprovedDpState {
    std::vector<StageState> states;
    std::vector<float> thresholds;
    std::vector<float> probs;
    std::vector<float> guess_path;
    solvers::BeamBounds beam;
};

ImprovedDpState run_improved_dp(const BankEngine& engine,
                                const GridConfig& config) {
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
    float snr_max         = prob.snr_final + 5.0F;
    solvers::BeamBounds beam;
    std::vector<float> guess_path;
    if (config.guess == "pilot" || config.guess == "window") {
        const SizeType npilot =
            config.guess == "window" ? (SizeType{1} << 15U) : SizeType{4096};
        const auto h1_pilot = engine.simulate_h1_scores(
            npilot, rng::derive_seed(prob.seed, 0x91107001ULL));
        std::vector<float> last_row(
            h1_pilot.begin() +
                static_cast<std::ptrdiff_t>((nstages - 1) * npilot),
            h1_pilot.end());
        std::ranges::sort(last_row);
        const float p99 =
            last_row[std::min(npilot - 1, static_cast<SizeType>(0.99 * npilot))];
        snr_max = std::max(snr_max, p99);
        const auto st = solvers::compute_pilot_stats(
            h1_pilot, npilot, nstages, prob.branching_pattern,
            config.trials_start, config.prob_min);
        guess_path = st.guess;
        beam       = (config.guess == "window")
                         ? st.window
                         : solvers::centred_beam(st.guess, config.beam_width, snr_max);
    } else {
        guess_path = solvers::guess_scheme(
            nstages, prob.snr_final, prob.branching_pattern,
            config.trials_start);
        beam = solvers::centred_beam(guess_path, config.beam_width, snr_max);
    }
    const auto thresholds =
        solvers::compute_thresholds(0.1F, snr_max, config.nthresholds);
    const SizeType nthr = thresholds.size();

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
    sim.init_folds(init_h0, nt, false, prob.seed, 20U, 0U);
    sim.init_folds(init_h1, nt, true, prob.seed, 20U, 1U);

    const StageState s_init = StageState::initial();
    const auto nt_f         = static_cast<float>(nt);

    for (SizeType istage = 0; istage < nstages; ++istage) {
        const auto cur_t_idx =
            solvers::beam_indices(thresholds, beam.lo[istage], beam.hi[istage]);
        const float branch_m = prob.branching_pattern[istage];

        if (istage == 0) {
            std::vector<float> g0, s0, g1, s1;
            sim.advance_and_score(init_h0, nt, g0, s0, nt, 0, false, prob.seed,
                                  22U, 0U, 0U, nthreads);
            sim.advance_and_score(init_h1, nt, g1, s1, nt, 0, true, prob.seed,
                                  24U, 0U, 1U, nthreads);

            for (const SizeType ith : cur_t_idx) {
                const float thr = thresholds[ith];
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

        // Active parents from istage - 1 (one simulation per parent cell!)
        struct ParentRef {
            SizeType jth;
            SizeType jp;
            SizeType cell;
        };
        std::vector<ParentRef> parents;
        const SizeType prev_base = (istage - 1) * plane;
        for (SizeType c = 0; c < plane; ++c) {
            if (!states[prev_base + c].is_empty && cur_f[c].h1_n > 0) {
                parents.push_back({c / nprobs, c % nprobs, c});
            }
        }
        if (parents.empty()) {
            break;
        }

        struct ParentOut {
            std::vector<float> g0, s0, g1, s1;
            bool has_h0{false};
        };
        std::vector<ParentOut> pouts(parents.size());

#if DTS_HAS_OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
#endif
        for (std::int64_t pi = 0; pi < static_cast<std::int64_t>(parents.size());
             ++pi) {
            const auto& pr  = parents[static_cast<SizeType>(pi)];
            const auto& pop = cur_f[pr.cell];
            auto& po        = pouts[static_cast<SizeType>(pi)];
            if (pop.h0_n > 0) {
                sim.advance_and_score(pop.h0, pop.h0_n, po.g0, po.s0, nt, istage,
                                      false, prob.seed, 22U,
                                      static_cast<uint32_t>(pr.cell), 0U, 1);
                po.has_h0 = true;
            }
            sim.advance_and_score(pop.h1, pop.h1_n, po.g1, po.s1, nt, istage,
                                  true, prob.seed, 24U,
                                  static_cast<uint32_t>(pr.cell), 1U, 1);
        }

        const SizeType cur_base = istage * plane;
        for (auto& c : nxt_f) {
            c = CellFolds{};
        }

        for (SizeType pi = 0; pi < parents.size(); ++pi) {
            const auto& pr      = parents[pi];
            const auto& prev_st = states[prev_base + pr.cell];
            const auto& po      = pouts[pi];
            const auto neigh = solvers::find_neighbouring_indices(
                cur_t_idx, pr.jth, config.thres_neigh);

            for (const SizeType ith : neigh) {
                const float thr = thresholds[ith];
                SizeType c0 = 0, c1 = 0;
                if (po.has_h0) {
                    for (SizeType t = 0; t < nt; ++t) {
                        c0 += (po.s0[t] > thr) ? 1 : 0;
                    }
                }
                for (SizeType t = 0; t < nt; ++t) {
                    c1 += (po.s1[t] > thr) ? 1 : 0;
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
                const SizeType dst = (ith * nprobs) + static_cast<SizeType>(ip);
                auto& dst_st       = states[cur_base + dst];
                if (dst_st.is_empty || cheaper(cand, dst_st, istage)) {
                    dst_st = cand;
                    if (istage + 1 < nstages) {
                        std::vector<float> k0, k1;
                        if (po.has_h0 && c0 > 0) {
                            k0.reserve(c0 * nbins);
                            for (SizeType t = 0; t < nt; ++t) {
                                if (po.s0[t] > thr) {
                                    k0.insert(k0.end(),
                                              po.g0.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                                              po.g0.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                                }
                            }
                        }
                        k1.reserve(c1 * nbins);
                        for (SizeType t = 0; t < nt; ++t) {
                            if (po.s1[t] > thr) {
                                k1.insert(k1.end(),
                                          po.g1.begin() + static_cast<std::ptrdiff_t>(t * nbins),
                                          po.g1.begin() + static_cast<std::ptrdiff_t>((t + 1) * nbins));
                            }
                        }
                        nxt_f[dst] = CellFolds{std::move(k0), c0, std::move(k1), c1};
                    }
                }
            }
        }
        cur_f.swap(nxt_f);
    }

    return ImprovedDpState{std::move(states), std::move(thresholds),
                           std::move(probs), std::move(guess_path),
                           std::move(beam)};
}

} // namespace

SolverResult solve_improved(const BankEngine& engine,
                            const GridConfig& config,
                            bool calibrate,
                            const CalibrationConfig& cal_cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.reset_telemetry();

    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    const double w_term    = static_cast<double>(prob.w_terminal);

    const auto dp          = run_improved_dp(engine, config);
    const auto& states     = dp.states;
    const auto& thresholds = dp.thresholds;
    const auto& probs      = dp.probs;
    const SizeType nthr    = thresholds.size();
    const SizeType nprobs  = probs.size();
    const SizeType plane   = nthr * nprobs;

    SolverResult out;
    out.solver_name = calibrate ? "improved_calibrated" : "improved";

    const SizeType last_base = (nstages - 1) * plane;
    if (!calibrate) {
        const SizeType best = solvers::best_terminal_cell(
            states, nstages, nthr, nprobs, prob.min_pd, w_term);
        if (best == std::numeric_limits<SizeType>::max()) {
            out.delivery = Delivery::kNoPath;
        } else {
            out.thresholds        = solvers::backtrack_path(
                states, thresholds, probs, nstages, nthr, nprobs, best);
            out.search_thresholds = out.thresholds;
            out.eval_states = solvers::backtrack_states(
                states, thresholds, probs, nstages, nthr, nprobs, best);
            out.peak_n = peak_population(out.eval_states);
            const auto& term      = states[last_base + best];
            out.claimed_c         = total_cost(term, w_term);
            out.claimed_pd        = static_cast<double>(term.success_h1_cumul);
            out.claimed_cost =
                out.claimed_pd > 0.0 ? out.claimed_c / out.claimed_pd
                                     : std::numeric_limits<double>::max();
            out.delivery = Delivery::kMet;
        }
    } else {
        // Independent re-evaluation of top-k terminal cells
        std::vector<std::pair<double, SizeType>> cands;
        for (SizeType c = 0; c < plane; ++c) {
            const auto& st = states[last_base + c];
            if (!st.is_empty && st.success_h1_cumul >= prob.min_pd) {
                cands.emplace_back(solvers::terminal_rank(st, w_term), c);
            }
        }
        std::ranges::sort(cands);
        const SizeType nk = std::min(cal_cfg.top_k, cands.size());
        double best_l     = std::numeric_limits<double>::max();
        for (SizeType i = 0; i < nk; ++i) {
            auto path = solvers::backtrack_path(states, thresholds, probs,
                                                nstages, nthr, nprobs,
                                                cands[i].second);
            if (path.empty()) {
                continue;
            }
            const auto ev = engine.evaluate_schedule(
                path, cal_cfg.ntrials,
                rng::derive_seed(prob.seed, 0xCA110000ULL + i), false);
            const double pd = static_cast<double>(ev.back().success_h1_cumul);
            const double c  = total_cost(ev.back(), w_term);
            const double l =
                pd > 0.0 ? c / pd : std::numeric_limits<double>::max();
            if (pd >= prob.min_pd && l < best_l) {
                best_l           = l;
                out.thresholds   = std::move(path);
                out.claimed_c    = c;
                out.claimed_pd   = pd;
                out.claimed_cost = l;
                out.eval_states  = ev;
                out.peak_n       = peak_population(ev);
            }
        }
        out.delivery =
            out.thresholds.empty() ? Delivery::kNoPath : Delivery::kMet;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.telemetry = engine.telemetry();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

GridTrace trace_improved(const BankEngine& engine,
                         const GridConfig& config,
                         float min_prob) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.reset_telemetry();

    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    const double w_term    = static_cast<double>(prob.w_terminal);

    auto dp               = run_improved_dp(engine, config);
    const SizeType nthr   = dp.thresholds.size();
    const SizeType nprobs = dp.probs.size();
    const SizeType plane  = nthr * nprobs;
    const SizeType base   = (nstages - 1) * plane;

    GridTrace trace;
    trace.thresholds_grid = dp.thresholds;
    trace.probs_grid      = dp.probs;
    trace.guess_path      = std::move(dp.guess_path);
    trace.beam_lo         = std::move(dp.beam.lo);
    trace.beam_hi         = std::move(dp.beam.hi);

    std::vector<SizeType> best_idx(
        nprobs, std::numeric_limits<SizeType>::max());
    std::vector<double> best_cost(
        nprobs, std::numeric_limits<double>::max());

    for (SizeType ith = 0; ith < nthr; ++ith) {
        for (SizeType ip = 0; ip < nprobs; ++ip) {
            const SizeType cell = (ith * nprobs) + ip;
            const auto& term    = dp.states[base + cell];
            if (term.is_empty || term.success_h1_cumul < min_prob) {
                continue;
            }
            const auto st_vec = solvers::backtrack_states(
                dp.states, dp.thresholds, dp.probs, nstages, nthr, nprobs,
                cell);
            if (st_vec.size() != nstages) {
                continue;
            }
            GridTracePath p;
            p.thresholds.resize(nstages);
            p.stage_n.resize(nstages);
            p.stage_pd.resize(nstages);
            for (SizeType s = 0; s < nstages; ++s) {
                p.thresholds[s] = st_vec[s].threshold;
                p.stage_n[s]    = static_cast<double>(st_vec[s].complexity);
                p.stage_pd[s] =
                    static_cast<double>(st_vec[s].success_h1_cumul);
            }
            p.final_c    = total_cost(term, w_term);
            p.final_pd   = static_cast<double>(term.success_h1_cumul);
            p.final_cost = p.final_pd > 0.0
                               ? (p.final_c / p.final_pd)
                               : std::numeric_limits<double>::max();
            p.prob_bin   = ip;

            const SizeType idx = trace.paths.size();
            trace.paths.push_back(std::move(p));
            if (trace.paths[idx].final_cost < best_cost[ip]) {
                best_cost[ip] = trace.paths[idx].final_cost;
                best_idx[ip]  = idx;
            }
        }
    }

    for (SizeType ip = 0; ip < nprobs; ++ip) {
        if (best_idx[ip] != std::numeric_limits<SizeType>::max()) {
            trace.frontier_indices.push_back(best_idx[ip]);
        }
    }

    const auto t1  = std::chrono::steady_clock::now();
    trace.solve_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return trace;
}

} // namespace dts
