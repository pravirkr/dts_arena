#include "dts/solver.hpp"
#include "solvers/grid_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

#include "dts/keyed_rng.hpp"

namespace dts::solvers {

SharedPassOutput run_shared_pass(const BankEngine& engine,
                                 const GridConfig& cfg,
                                 const std::vector<float>* custom_guess,
                                 uint64_t pass_seed,
                                 const std::vector<float>* cost_to_go) {
    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    const SizeType nbins   = engine.nbins();
    const SizeType nh0     = cfg.ntrials;
    const SizeType nh1 =
        std::min<SizeType>(SizeType{16} * nh0, SizeType{1} << 20U);
    const int nthreads     = std::max(cfg.nthreads, 1);
    const double w_term    = static_cast<double>(prob.w_terminal);
    // Minimum H0 survivor count floor in DP state pass rate (8 per 1024). Survivor folds still keep the actual survivors.
    const SizeType h0_floor =
        std::max<SizeType>(SizeType{1}, (SizeType{8} * nh0) / SizeType{1024});

    CpuFoldSim sim(engine);

    // 1. Shared unpruned H1 signal bank (uses engine — CPU or CUDA!)
    auto h1_scores = engine.simulate_h1_scores(
        nh1, rng::derive_seed(pass_seed, 0x54A2ED01ULL));

    // Compute p99 of final stage for threshold grid upper bound
    std::vector<float> last_row(h1_scores.begin() +
                                    static_cast<std::ptrdiff_t>((nstages - 1) * nh1),
                                h1_scores.end());
    std::ranges::sort(last_row);
    const float p99 = last_row[std::min(nh1 - 1, static_cast<SizeType>(0.99 * nh1))];
    const float snr_max = std::max(prob.snr_final + 5.0F, p99);

    auto probs = shared_probability_grid(prob.min_pd, cfg.nprobs);
    const SizeType nprobs = probs.size();
    auto thresholds = compute_thresholds(0.1F, snr_max, cfg.nthresholds);
    const SizeType nthr = thresholds.size();

    auto stats = compute_pilot_stats(h1_scores, nh1, nstages,
                                     prob.branching_pattern, cfg.trials_start,
                                     probs.front());
    const std::vector<float>& guess_use =
        (custom_guess != nullptr && custom_guess->size() == nstages)
            ? *custom_guess
            : stats.guess;
    const BeamBounds beam =
        guided_beam(stats.window, guess_use, stats.sigma, cfg.beam_sigma);

    const SizeType plane = nthr * nprobs;
    std::vector<StageState> states(nstages * plane);

    // Compact per-cell storage for current & previous stage:
    // H0 surviving folds + H1 alive bitset (nh1 / 64 uint64_t words).
    const SizeType nwords = (nh1 + 63U) / 64U;
    struct CellPop {
        std::vector<float> h0_folds;
        SizeType h0_count{0};
        std::vector<uint64_t> h1_mask;
        SizeType h1_count{0};
    };

    std::vector<CellPop> cur_pop(plane);
    std::vector<CellPop> nxt_pop(plane);

    // Stage 0 initial H0 population
    std::vector<float> init_h0;
    sim.init_folds(init_h0, nh0, false, pass_seed, 10U, 0U);
    std::vector<uint64_t> all_h1(nwords, ~uint64_t{0});
    if ((nh1 & 63U) != 0U) {
        all_h1.back() = (uint64_t{1} << (nh1 & 63U)) - 1ULL;
    }

    auto popcount_and = [&](const std::vector<uint64_t>& mask,
                            const float* stage_h1,
                            float thr,
                            std::vector<uint64_t>& out_mask) -> SizeType {
        out_mask.assign(nwords, 0ULL);
        SizeType cnt = 0;
        for (SizeType w = 0; w < nwords; ++w) {
            uint64_t m = mask[w];
            if (m == 0ULL) {
                continue;
            }
            uint64_t keep = 0ULL;
            const SizeType base = w * 64U;
            while (m != 0ULL) {
                const auto bit = static_cast<SizeType>(__builtin_ctzll(m));
                m &= (m - 1ULL);
                const SizeType idx = base + bit;
                if (idx < nh1 && stage_h1[idx] > thr) {
                    keep |= (uint64_t{1} << bit);
                    ++cnt;
                }
            }
            out_mask[w] = keep;
        }
        return cnt;
    };

    const StageState s_init = StageState::initial();
    const auto nh0_f        = static_cast<float>(nh0);
    const auto nh1_f        = static_cast<float>(nh1);

    for (SizeType istage = 0; istage < nstages; ++istage) {
        const auto cur_t_idx =
            beam_indices(thresholds, beam.lo[istage], beam.hi[istage]);
        const float* stage_h1 = h1_scores.data() + (istage * nh1);
        const float branch_m  = prob.branching_pattern[istage];

        if (istage == 0) {
            std::vector<float> gen_h0;
            std::vector<float> sc_h0;
            sim.advance_and_score(init_h0, nh0, gen_h0, sc_h0, nh0, 0, false,
                                  pass_seed, 12U, 0U, 0U, nthreads);
            for (const SizeType ith : cur_t_idx) {
                const float thr = thresholds[ith];
                std::vector<uint64_t> m_out;
                const SizeType h1_c = popcount_and(all_h1, stage_h1, thr, m_out);
                if (h1_c == 0) {
                    continue;
                }
                const float p_h1 = static_cast<float>(h1_c) / nh1_f;
                const IndexType ip = find_lower_bin_index(probs, p_h1);
                if (ip < 0) {
                    continue;
                }
                SizeType h0_c = 0;
                std::vector<float> h0_kept;
                h0_kept.reserve(nh0 * nbins);
                for (SizeType t = 0; t < nh0; ++t) {
                    if (sc_h0[t] > thr) {
                        h0_kept.insert(h0_kept.end(),
                                       gen_h0.begin() +
                                           static_cast<std::ptrdiff_t>(t * nbins),
                                       gen_h0.begin() +
                                           static_cast<std::ptrdiff_t>((t + 1) *
                                                                       nbins));
                        ++h0_c;
                    }
                }
                const float p_h0 =
                    static_cast<float>(std::max(h0_c, h0_floor)) / nh0_f;
                const StageState st = s_init.gen_next(thr, p_h0, p_h1, branch_m);
                const SizeType cell = (ith * nprobs) + static_cast<SizeType>(ip);
                states[cell]        = st;
                cur_pop[cell]       = CellPop{
                    .h0_folds = std::move(h0_kept),
                    .h0_count = h0_c,
                    .h1_mask  = std::move(m_out),
                    .h1_count = h1_c,
                };
            }
            continue;
        }

        // Collect active parent cells from istage - 1
        struct ParentRef {
            SizeType jth;
            SizeType jp;
            SizeType cell;
        };
        std::vector<ParentRef> parents;
        const SizeType prev_base = (istage - 1) * plane;
        for (SizeType cell = 0; cell < plane; ++cell) {
            if (!states[prev_base + cell].is_empty && cur_pop[cell].h1_count > 0) {
                parents.push_back({cell / nprobs, cell % nprobs, cell});
            }
        }
        if (parents.empty()) {
            break;
        }

        // Pre-simulate each parent's H0 fold advancement in parallel
        struct ParentSim {
            std::vector<float> gen_h0;
            std::vector<float> sc_h0;
            bool has_h0{false};
        };
        std::vector<ParentSim> psims(parents.size());

#if DTS_HAS_OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
#endif
        for (std::int64_t pi = 0; pi < static_cast<std::int64_t>(parents.size());
             ++pi) {
            const auto& pr  = parents[static_cast<SizeType>(pi)];
            const auto& pop = cur_pop[pr.cell];
            if (pop.h0_count == 0) {
                continue;
            }
            auto& ps = psims[static_cast<SizeType>(pi)];
            sim.advance_and_score(pop.h0_folds, pop.h0_count, ps.gen_h0,
                                  ps.sc_h0, nh0, istage, false, pass_seed, 12U,
                                  static_cast<uint32_t>(pr.cell), 0U, 1);
            ps.has_h0 = true;
        }

        const SizeType cur_base = istage * plane;
        for (auto& c : nxt_pop) {
            c = CellPop{};
        }

        // Deterministic transition commit (matches sequential parent order)
        for (SizeType pi = 0; pi < parents.size(); ++pi) {
            const auto& pr       = parents[pi];
            const auto& prev_st  = states[prev_base + pr.cell];
            const auto& prev_pop = cur_pop[pr.cell];
            const auto& ps       = psims[pi];

            for (const SizeType ith : cur_t_idx) {
                const float thr = thresholds[ith];
                if (!within_reach(thr, guess_use[istage], thresholds[pr.jth],
                                  guess_use[istage - 1], stats.sigma[istage],
                                  cfg.reach_sigma)) {
                    continue;
                }
                std::vector<uint64_t> m_out;
                const SizeType h1_c =
                    popcount_and(prev_pop.h1_mask, stage_h1, thr, m_out);
                if (h1_c == 0) {
                    continue;
                }
                const float p_h1_cumul = static_cast<float>(h1_c) / nh1_f;
                const IndexType ip     = find_lower_bin_index(probs, p_h1_cumul);
                if (ip < 0) {
                    continue;
                }
                const float p_h1_step =
                    static_cast<float>(h1_c) /
                    static_cast<float>(prev_pop.h1_count);

                SizeType h0_c = 0;
                if (ps.has_h0) {
                    for (SizeType t = 0; t < nh0; ++t) {
                        h0_c += (ps.sc_h0[t] > thr) ? 1 : 0;
                    }
                }
                const float p_h0 =
                    static_cast<float>(std::max(h0_c, h0_floor)) / nh0_f;
                StageState cand =
                    prev_st.gen_next(thr, p_h0, p_h1_step, branch_m);
                cand.success_h1_cumul = p_h1_cumul;
                cand.cost =
                    static_cast<float>(total_cost(cand, istage + 1 == nstages ? w_term : 0.0) /
                                       static_cast<double>(p_h1_cumul));

                const SizeType dst_cell =
                    (ith * nprobs) + static_cast<SizeType>(ip);
                auto& dst_st = states[cur_base + dst_cell];
                const auto rank_state = [&](const StageState& st) {
                    if (istage + 1 == nstages) {
                        return terminal_rank(st, w_term);
                    }
                    if (cost_to_go != nullptr &&
                        cost_to_go->size() == nstages &&
                        (*cost_to_go)[istage] > 0.0F) {
                        return static_cast<double>(st.complexity_cumul) +
                               (static_cast<double>((*cost_to_go)[istage]) *
                                static_cast<double>(st.complexity));
                    }
                    return static_cast<double>(st.complexity_cumul);
                };
                const bool better =
                    dst_st.is_empty || (rank_state(cand) < rank_state(dst_st));
                if (better) {
                    dst_st = cand;
                    std::vector<float> kept;
                    if (ps.has_h0 && h0_c > 0 && istage + 1 < nstages) {
                        kept.reserve(h0_c * nbins);
                        for (SizeType t = 0; t < nh0; ++t) {
                            if (ps.sc_h0[t] > thr) {
                                kept.insert(
                                    kept.end(),
                                    ps.gen_h0.begin() +
                                        static_cast<std::ptrdiff_t>(t * nbins),
                                    ps.gen_h0.begin() +
                                        static_cast<std::ptrdiff_t>((t + 1) *
                                                                    nbins));
                            }
                        }
                    }
                    nxt_pop[dst_cell] = CellPop{
                        .h0_folds = std::move(kept),
                        .h0_count = h0_c,
                        .h1_mask  = std::move(m_out),
                        .h1_count = h1_c,
                    };
                }
            }
        }
        cur_pop.swap(nxt_pop);
    }

    SizeType best = best_terminal_cell(states, nstages, nthr, nprobs,
                                       prob.min_pd, w_term);
    if (best == std::numeric_limits<SizeType>::max()) {
        float best_pd = 0.0F;
        for (SizeType i = 0; i < plane; ++i) {
            const auto& st = states[((nstages - 1) * plane) + i];
            if (!st.is_empty && st.success_h1_cumul > best_pd) {
                best_pd = st.success_h1_cumul;
                best    = i;
            }
        }
    }
    auto path = backtrack_path(states, thresholds, probs, nstages, nthr, nprobs,
                               best);
    return SharedPassOutput{
        .states     = std::move(states),
        .thresholds = std::move(thresholds),
        .probs      = std::move(probs),
        .h1_scores  = std::move(h1_scores),
        .best_cell  = best,
        .best_path  = std::move(path),
    };
}

} // namespace dts::solvers

namespace dts {

SolverResult solve_shared(const BankEngine& engine, const GridConfig& config) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.reset_telemetry();
    const auto& prob = engine.problem();

    auto pass = solvers::run_shared_pass(engine, config, nullptr, prob.seed);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (pass.best_path.empty()) {
        SolverResult out;
        out.solver_name        = "shared";
        out.delivery           = Delivery::kNoPath;
        out.telemetry.solve_ms = ms;
        return out;
    }

    const SizeType plane = pass.thresholds.size() * pass.probs.size();
    const auto& term =
        pass.states[((engine.nstages() - 1) * plane) + pass.best_cell];
    const double search_c = total_cost(term, prob.w_terminal);
    const double search_pd = static_cast<double>(term.success_h1_cumul);

    if (!config.run_solve) {
        SolverResult out;
        out.solver_name       = "shared_raw";
        out.thresholds        = pass.best_path;
        out.search_thresholds = pass.best_path;
        out.eval_states       = solvers::backtrack_states(
            pass.states, pass.thresholds, pass.probs, engine.nstages(),
            pass.thresholds.size(), pass.probs.size(), pass.best_cell);
        out.peak_n            = peak_population(out.eval_states);
        out.claimed_c         = search_c;
        out.claimed_pd        = search_pd;
        out.claimed_cost      = search_pd > 0.0 ? search_c / search_pd
                                                : std::numeric_limits<double>::max();
        out.telemetry         = engine.telemetry();
        out.telemetry.solve_ms = ms;
        return out;
    }

    return solvers::finalize_grid_solution(
        engine, "shared", std::move(pass.best_path), search_c, search_pd,
        config.solve_nbank, config.solve_nnoise, ms);
}

} // namespace dts
