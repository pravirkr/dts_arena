#include "dts/solver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"
#include "solvers/descent_samples.hpp"
#include "solvers/descent_starts.hpp"

namespace dts {

namespace {

using detail::analytical_start;
using detail::flat_start;
using detail::make_blocks;
using detail::NoiseBank;
using detail::shift_to_target;
using detail::SignalSample;
using detail::smooth_start;

constexpr uint64_t kSignalDescent = 0xDE5C0001ULL;
constexpr uint64_t kNoiseDescent  = 0xDE5C1000ULL;
constexpr uint64_t kBankPin       = 0xDE5C0002ULL;
constexpr uint64_t kBankReport    = 0xDE5C0003ULL;
constexpr uint64_t kNoiseReport   = 0xDE5C0004ULL;
constexpr uint64_t kNoiseStart    = 0xDE5C0005ULL;
constexpr uint64_t kNoiseAudit    = 0xDE5C0006ULL;
constexpr uint64_t kNoiseProp     = 0xDE5C0007ULL;

constexpr SizeType kStartTrials     = SizeType{1} << 12U;
constexpr double kAuditKappa        = 1.645;
constexpr double kAuditMinEffRoots  = 32.0;
constexpr double kAuditMaxRootShare = 0.10;
constexpr double kRepeatDrop        = 0.25;
constexpr float kMarginGuard        = 0.02F;
constexpr double kAccept            = 1.0 - 1e-4;

double choose_moves(std::span<const double> dc_up,
                    std::span<const double> dp_up,
                    std::span<const double> dc_dn,
                    std::span<const double> dp_dn,
                    std::span<const uint8_t> room_dn,
                    double lam,
                    std::vector<int>& step) {
    double dp = 0.0;
    for (SizeType k = 0; k < step.size(); ++k) {
        const double gain_up = -dc_up[k] + (lam * dp_up[k]);
        const double gain_dn = room_dn[k] != 0
                                   ? (lam * dp_dn[k]) - dc_dn[k]
                                   : std::numeric_limits<double>::lowest();
        step[k]              = 0;
        if (gain_up > 0.0 && gain_up >= gain_dn) {
            step[k] = 1;
            dp += dp_up[k];
        } else if (gain_dn > 0.0) {
            step[k] = -1;
            dp += dp_dn[k];
        }
    }
    return dp;
}

void validate_descent_config(const DescentConfig& config,
                             ScoreMode score_mode,
                             SizeType nstages) {
    constexpr SizeType kMaxTrials = SizeType{1} << 20U;
    if (!utils::is_finite(config.fap) || config.fap < 0.0 ||
        config.fap >= 1.0) {
        throw std::invalid_argument("descent: fap must be in [0, 1)");
    }
    if (config.fap > 0.0 && score_mode != ScoreMode::kBoxcarGlrt) {
        // fap_threshold() is the Gaussian tail of single boxcars; the other
        // scores have another noise distribution.
        throw std::invalid_argument(
            "descent: fap > 0 needs score_mode 'boxcar_glrt' (its noise tail "
            "is not that of '" +
            score_mode_to_string(score_mode) +
            "'); set final_threshold instead");
    }
    if (!utils::is_finite(config.final_threshold) ||
        config.final_threshold < 0.0F) {
        throw std::invalid_argument(
            "descent: final_threshold must be finite and >= 0");
    }
    if (config.nsignal == 0 || config.nsignal > kMaxTrials) {
        throw std::invalid_argument("descent: nsignal must be in [1, 2^20]");
    }
    for (SizeType i = 0; i < config.passes.size(); ++i) {
        const auto& pass = config.passes[i];
        if (pass.ntrials == 0 || pass.ntrials > kMaxTrials) {
            throw std::invalid_argument(
                "descent: pass ntrials must be in [1, 2^20]");
        }
        if (!utils::is_finite(pass.margin) || pass.margin <= 0.0F ||
            !utils::is_finite(pass.step) || pass.step <= 0.0F ||
            pass.step >= pass.margin ||
            (pass.margin - pass.step) <= kMarginGuard) {
            throw std::invalid_argument(
                "descent: pass margin/step must satisfy 0 < step < margin - 0.02");
        }
        if (pass.min_block == 0 || pass.min_block > pass.max_block) {
            throw std::invalid_argument(
                "descent: pass requires 1 <= min_block <= max_block");
        }
    }
    if (!config.start.empty()) {
        if (config.start.size() != nstages) {
            throw std::invalid_argument(
                "descent: start must have one starting threshold per stage");
        }
        if (!utils::all_finite(config.start)) {
            throw std::invalid_argument("descent: start must be finite");
        }
    }
}

} // namespace

SolverResult solve_descent(const BankEngine& engine,
                           const DescentConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    engine.reset_telemetry();
    const auto scratch = engine.keep_scratch();

    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    validate_descent_config(config, prob.score_mode, nstages);
    const uint64_t seed    = prob.seed;
    const auto& branching  = prob.branching_pattern;
    const double p         = static_cast<double>(prob.min_pd);
    const double w_term    = static_cast<double>(prob.w_terminal);
    const bool free_pd     = prob.pd_policy == PdPolicy::kFree;

    const SizeType nbank =
        config.nbank > 0 ? config.nbank : (SizeType{1} << 17U);
    const SizeType nnoise =
        config.nnoise > 0 ? config.nnoise : (SizeType{1} << 15U);
    const double target =
        config.disable_pin_guard
            ? p
            : std::min(1.0, p + (2.0 * std::sqrt(p * (1.0 - p) /
                                                 static_cast<double>(nbank))));

    float eff_floor = config.final_threshold;
    if (config.fap > 0.0) {
        // Templates: every start bin of every box width.
        const auto ntemplates =
            static_cast<double>(engine.nbins() * engine.widths().size());
        eff_floor = std::max(eff_floor, fap_threshold(config.fap, ntemplates));
    }
    const bool has_floor = eff_floor > 0.0F;
    const float floor    = has_floor ? eff_floor
                                     : std::numeric_limits<float>::lowest();
    const int nthreads   = std::max(config.nthreads, 1);

    SolverResult out;
    out.solver_name = "descent";

    constexpr SizeType kAll         = SizeType{1} << 20U;
    std::vector<DescentPass> levels = {
        {SizeType{1} << 12U, 0.4F, 0.2F, 1, kAll},
        {SizeType{1} << 13U, 0.3F, 0.1F, 1, 32},
        {SizeType{1} << 13U, 0.2F, 0.05F, 1, 8}};
    const bool adaptive = config.passes.empty();

    SignalSample signal(engine.simulate_h1_scores(
                            config.nsignal,
                            rng::derive_seed(seed, kSignalDescent)),
                        nstages, config.nsignal);

    double ceiling = 1.0;
    if (has_floor) {
        ceiling = signal.ceiling(floor);
        out.diagnostics.emplace_back("pd_ceiling", ceiling);
        if (ceiling < target) {
            out.claimed_pd = ceiling;
            out.delivery   = Delivery::kShort;
            return out;
        }
    }

    const auto& mean = signal.mean();
    const auto& sd   = signal.sd();

    const auto pin_to = [&](std::vector<float>& schedule, double target_pd) {
        schedule[nstages - 1] = std::max(schedule[nstages - 1], floor);
        if (has_floor && schedule[nstages - 1] <= floor) {
            schedule[nstages - 1] = floor;
            const float rest =
                signal.pin_shift(schedule, target_pd, nstages - 1);
            for (SizeType s = 0; s + 1 < nstages; ++s) {
                schedule[s] += rest;
            }
            return;
        }
        const float shift = signal.pin_shift(schedule, target_pd, nstages);
        if (schedule[nstages - 1] + shift >= floor) {
            for (SizeType s = 0; s < nstages; ++s) {
                schedule[s] += shift;
            }
            return;
        }
        schedule[nstages - 1] = floor;
        const float rest = signal.pin_shift(schedule, target_pd, nstages - 1);
        for (SizeType s = 0; s + 1 < nstages; ++s) {
            schedule[s] += rest;
        }
    };
    const auto pin = [&](std::vector<float>& schedule) {
        pin_to(schedule, target);
    };

    const double se_search =
        std::sqrt(target * (1.0 - target) / static_cast<double>(signal.size()));
    const double interior_margin =
        std::max(0.15 * std::min(target, 1.0 - target), 6.0 * se_search);

    bool flat_or_interior_start = false;
    bool chose_analytical       = false;
    std::vector<float> g_analytical;
    std::vector<float> g;

    if (config.start.empty()) {
        g = flat_start(signal, target);
        pin(g);
        std::vector<float> smooth = smooth_start(signal);
        pin(smooth);
        std::vector<float> analytical =
            analytical_start(signal, branching, target, w_term);
        const bool has_analytical = !analytical.empty();
        if (has_analytical) {
            pin(analytical);
            g_analytical = analytical;
        }

        const uint64_t noise_seed = rng::derive_seed(seed, kNoiseStart);
        const auto cost_of        = [&](const std::vector<float>& schedule) {
            return total_cost(
                engine.evaluate_schedule(schedule, kStartTrials, noise_seed, true)
                    .back(),
                w_term);
        };
        const double cost_flat       = cost_of(g);
        const double cost_smooth     = cost_of(smooth);
        const double cost_analytical = has_analytical
                                           ? cost_of(analytical)
                                           : std::numeric_limits<double>::max();
        const double best_shaped = std::min(cost_smooth, cost_analytical);
        out.diagnostics.emplace_back("start_cost_ratio",
                                     best_shaped / cost_flat);
        if (has_analytical) {
            out.diagnostics.emplace_back("start_analytical_ratio",
                                         cost_analytical / cost_flat);
        }

        int start_kind   = 0;
        double best_rank = cost_flat;
        if (!free_pd) {
            if (cost_smooth < best_rank) {
                g          = std::move(smooth);
                best_rank  = cost_smooth;
                start_kind = 1;
            }
            if (has_analytical && cost_analytical < best_rank) {
                g          = std::move(analytical);
                best_rank  = cost_analytical;
                start_kind = 2;
            }
            flat_or_interior_start = (start_kind == 0);
        } else {
            const double pd_flat     = signal.pd(g, signal.size());
            const double pd_smooth   = signal.pd(smooth, signal.size());
            const double rank_flat   = cost_flat / std::max(pd_flat, 1e-9);
            const double rank_smooth = cost_smooth / std::max(pd_smooth, 1e-9);
            best_rank                = rank_flat;
            if (rank_smooth < best_rank) {
                g          = std::move(smooth);
                best_rank  = rank_smooth;
                start_kind = 1;
            }
            if (has_analytical) {
                const double pd_ana = signal.pd(analytical, signal.size());
                const double rank_ana =
                    cost_analytical / std::max(pd_ana, 1e-9);
                if (rank_ana < best_rank) {
                    g          = std::move(analytical);
                    best_rank  = rank_ana;
                    start_kind = 2;
                }
            }
            const double p_max = std::min(0.995, has_floor ? ceiling : 1.0);
            const double p_first =
                std::min(p_max, std::max(target * 1.4, target + 0.03));
            const auto probe_flat = [&](double p_try) {
                std::vector<float> cand = flat_start(signal, p_try);
                pin_to(cand, p_try);
                const double pd_c = signal.pd(cand, signal.size());
                const double rk   = cost_of(cand) / std::max(pd_c, 1e-9);
                return std::tuple{std::move(cand), pd_c, rk};
            };
            if (p_first > target + 1e-4) {
                auto [cand1, pd1, rk1] = probe_flat(p_first);
                if (rk1 < rank_flat) {
                    std::vector<std::pair<double, double>> pts = {
                        {target, rank_flat}, {p_first, rk1}};
                    double best_p = p_first;
                    if (rk1 < best_rank) {
                        g          = std::move(cand1);
                        best_rank  = rk1;
                        best_p     = p_first;
                        start_kind = 0;
                    }
                    constexpr std::array<double, 9> kLadder = {
                        0.14, 0.22, 0.35, 0.50, 0.65, 0.80, 0.90, 0.96, 0.995};
                    for (double p_raw : kLadder) {
                        const double p_try = std::min(p_raw, p_max);
                        if (p_try <= pts.back().first + 0.01) {
                            continue;
                        }
                        auto [cand, pd_c, rk] = probe_flat(p_try);
                        pts.emplace_back(p_try, rk);
                        if (rk < best_rank) {
                            g          = std::move(cand);
                            best_rank  = rk;
                            best_p     = p_try;
                            start_kind = 0;
                        } else if (rk > 1.02 * best_rank) {
                            break;
                        }
                        if (p_try >= p_max - 1e-4) {
                            break;
                        }
                    }
                    SizeType ibest = 0;
                    for (SizeType i = 1; i < pts.size(); ++i) {
                        if (pts[i].second < pts[ibest].second) {
                            ibest = i;
                        }
                    }
                    double p_lo = ibest > 0 ? pts[ibest - 1].first : target;
                    double p_hi =
                        ibest + 1 < pts.size() ? pts[ibest + 1].first : p_max;
                    double p_mid = pts[ibest].first;
                    for (int iter = 0; iter < 3; ++iter) {
                        const double p_try = (p_hi - p_mid > p_mid - p_lo)
                                                 ? 0.5 * (p_mid + p_hi)
                                                 : 0.5 * (p_lo + p_mid);
                        if (std::abs(p_try - p_mid) < 0.005) {
                            break;
                        }
                        auto [cand, pd_c, rk] = probe_flat(p_try);
                        if (rk < best_rank) {
                            if (p_try < p_mid) {
                                p_hi = p_mid;
                            } else {
                                p_lo = p_mid;
                            }
                            p_mid      = p_try;
                            g          = std::move(cand);
                            best_rank  = rk;
                            best_p     = p_try;
                            start_kind = 0;
                        } else if (p_try < p_mid) {
                            p_lo = p_try;
                        } else {
                            p_hi = p_try;
                        }
                    }
                    if (best_p > target + 1e-4) {
                        std::vector<float> smooth_hi = smooth_start(signal);
                        pin_to(smooth_hi, best_p);
                        const double pd_sh =
                            signal.pd(smooth_hi, signal.size());
                        const double rk_sh =
                            cost_of(smooth_hi) / std::max(pd_sh, 1e-9);
                        if (rk_sh < best_rank) {
                            g          = std::move(smooth_hi);
                            best_rank  = rk_sh;
                            start_kind = 1;
                        }
                        std::vector<float> ana_hi = analytical_start(signal, branching, best_p, w_term);
                        if (!ana_hi.empty()) {
                            pin_to(ana_hi, best_p);
                            const double pd_ah =
                                signal.pd(ana_hi, signal.size());
                            const double rk_ah =
                                cost_of(ana_hi) / std::max(pd_ah, 1e-9);
                            if (rk_ah < best_rank) {
                                g          = std::move(ana_hi);
                                best_rank  = rk_ah;
                                start_kind = 2;
                            }
                        }
                    }
                }
            }
            const double pd_start = signal.pd(g, signal.size());
            flat_or_interior_start =
                (start_kind == 0) || (pd_start > target + interior_margin);
        }
        chose_analytical = (start_kind == 2);
        out.diagnostics.emplace_back("start_kind",
                                     static_cast<double>(start_kind));
    } else {
        g = config.start;
        if (config.start_zscores) {
            for (SizeType s = 0; s < nstages; ++s) {
                g[s] = mean[s] - (config.start[s] * sd[s]);
            }
        }
        if (free_pd) {
            g[nstages - 1] = std::max(g[nstages - 1], floor);
            if (signal.pd(g, signal.size()) < target) {
                pin(g);
            }
        } else {
            pin(g);
        }
    }

    if (adaptive && flat_or_interior_start) {
        levels.insert(levels.begin(),
                      {SizeType{1} << 12U, 0.8F, 0.4F, 1, kAll});
    }
    const auto& passes       = adaptive ? levels : config.passes;
    const double repeat_drop = (free_pd && flat_or_interior_start)
                                   ? 0.05
                                   : (chose_analytical ? 0.10 : kRepeatDrop);

    std::vector<SizeType> scales;
    if (free_pd && nstages > 1) {
        scales.push_back(nstages);
    }
    for (SizeType size = std::bit_ceil(std::max<SizeType>(nstages, 2)) / 2;
         size >= 1; size /= 2) {
        scales.push_back(size);
    }

    SizeType nmoves = 0;
    bool repeat     = false;
    std::vector<double> dc_up, dc_dn, dp_up, dp_dn;
    std::vector<float> g_ref(nstages);
    std::vector<float> candidate(nstages);
    SizeType ipass = 0;

    for (SizeType ilevel = 0; ilevel < 2 * passes.size(); ++ilevel) {
        const auto& pass = passes[ilevel / 2];
        if (ilevel % 2 == 1 && !repeat) {
            continue;
        }
        const float d = pass.step;
        std::vector<float> down(nstages, d);
        for (SizeType s = 0; s < nstages; ++s) {
            g_ref[s] = g[s] - pass.margin;
        }
        NoiseBank bank(
            engine.simulate_h0_genealogy(
                g_ref, pass.ntrials,
                rng::derive_seed(seed, kNoiseDescent + ipass)),
            branching, w_term);
        signal.prepare_pass(g_ref);
        double cost   = bank.evaluate(g, d);
        double pd_cur = free_pd ? signal.pd_active(g) : target;
        bank.accept(g);
        const double rank_begin =
            free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;

        for (const SizeType size : scales) {
            const bool is_global_shift = free_pd && size == nstages;
            if (!is_global_shift &&
                (size > pass.max_block || size < pass.min_block)) {
                continue;
            }
            const auto blocks = make_blocks(
                nstages, size,
                (ipass % 2 == 1 && size > 1 && !is_global_shift) ? size / 2
                                                                 : 0);
            if (has_floor) {
                down[nstages - 1] = std::clamp(g[nstages - 1] - floor, 0.0F, d);
            }
            bank.block_deltas(blocks, d, down, dc_up, dc_dn, nthreads);
            signal.block_deltas(g, blocks, d, down, dp_up, dp_dn, nthreads);

            std::vector<uint8_t> room(blocks.size());
            double saved = 0.0;
            double lost  = 0.0;
            for (SizeType k = 0; k < blocks.size(); ++k) {
                bool ok = true;
                for (SizeType s = blocks[k].a; s < blocks[k].b && ok; ++s) {
                    ok = g[s] - down[s] > g_ref[s] + kMarginGuard;
                }
                room[k] = ok ? 1 : 0;
                saved -= dc_up[k];
                lost -= dp_up[k];
            }
            std::vector<int> step(blocks.size(), 0);
            bool binds = !free_pd;
            if (!free_pd) {
                double lo  = 0.0;
                double hi  = -1.0;
                double lam = std::max(saved / std::max(lost, 1e-12), 1e-9);
                for (int i = 0; i < 60; ++i) {
                    const double dp = choose_moves(dc_up, dp_up, dc_dn, dp_dn,
                                                   room, lam, step);
                    if (dp < 0.0) {
                        lo  = lam;
                        lam = hi < 0.0 ? lam * 2.0 : 0.5 * (lo + hi);
                    } else {
                        hi  = lam;
                        lam = 0.5 * (lo + hi);
                    }
                }
                choose_moves(dc_up, dp_up, dc_dn, dp_dn, room,
                             hi < 0.0 ? lam : hi, step);
            } else {
                const double lam_lo  = cost / std::max(pd_cur, 1e-9);
                const double dp_free = choose_moves(dc_up, dp_up, dc_dn, dp_dn,
                                                    room, lam_lo, step);
                binds                = (pd_cur + dp_free) < target;
                if (binds) {
                    const double need = target - pd_cur;
                    double lo         = lam_lo;
                    double hi         = -1.0;
                    double lam =
                        std::max({lam_lo * 2.0, saved / std::max(lost, 1e-12),
                                  lo + 1e-9});
                    for (int i = 0; i < 60; ++i) {
                        const double dp = choose_moves(dc_up, dp_up, dc_dn,
                                                       dp_dn, room, lam, step);
                        if (dp < need) {
                            lo  = lam;
                            lam = hi < 0.0 ? lam * 2.0 : 0.5 * (lo + hi);
                        } else {
                            hi  = lam;
                            lam = 0.5 * (lo + hi);
                        }
                    }
                    choose_moves(dc_up, dp_up, dc_dn, dp_dn, room,
                                 hi < 0.0 ? lam : hi, step);
                }
            }
            if (std::ranges::all_of(step, [](int s) { return s == 0; })) {
                continue;
            }
            candidate = g;
            for (SizeType k = 0; k < blocks.size(); ++k) {
                for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                    candidate[s] +=
                        step[k] > 0 ? d : (step[k] < 0 ? -down[s] : 0.0F);
                }
            }
            candidate[nstages - 1] = std::max(candidate[nstages - 1], floor);
            double pd_cand         = target;
            if (!free_pd || binds) {
                pin(candidate);
            } else {
                bool above_pre = true;
                for (SizeType s = 0; s < nstages && above_pre; ++s) {
                    above_pre = candidate[s] > g_ref[s];
                }
                if (!above_pre) {
                    continue;
                }
                pd_cand = signal.pd_active(candidate);
                if (pd_cand < target) {
                    pin(candidate);
                    binds = true;
                }
            }
            bool above = true;
            for (SizeType s = 0; s < nstages && above; ++s) {
                above = candidate[s] > g_ref[s];
            }
            if (!above) {
                continue;
            }
            if (free_pd && binds) {
                pd_cand = signal.pd_active(candidate);
            }
            const double cost_candidate = bank.evaluate(candidate, d);
            const double rank_candidate =
                free_pd ? (cost_candidate / std::max(pd_cand, 1e-9))
                        : cost_candidate;
            const double rank_cur =
                free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;
            if (rank_candidate < kAccept * rank_cur) {
                bank.accept(candidate);
                g      = candidate;
                cost   = cost_candidate;
                pd_cur = pd_cand;
                ++nmoves;
            } else {
                bank.reject();
            }
        }
        ++ipass;
        const double rank_end =
            free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;
        repeat = adaptive && ilevel % 2 == 0 &&
                 rank_end < (1.0 - repeat_drop) * rank_begin;
    }

    out.search_thresholds = g;
    const double search_pd = signal.pd(g, signal.size());

    // Fresh pin + optional 2-bit union paired audit
    const SizeType n        = nbank;
    const bool interior     = free_pd && (search_pd > target + interior_margin);
    const uint64_t pin_seed = rng::derive_seed(seed, kBankPin);
    std::unique_ptr<SignalBank> pin_bank;
    const auto get_pin_bank = [&]() -> const SignalBank& {
        if (!pin_bank) {
            pin_bank = engine.make_signal_bank(n, pin_seed);
        }
        return *pin_bank;
    };
    const auto pin_on_bank = [&](std::vector<float>& sched,
                                 bool is_interior) -> std::pair<float, double> {
        constexpr float kPinCut = -0.5F;
        float applied_shift     = 0.0F;
        double pd_bank          = target;
        const auto count_above  = [&](const std::vector<float>& margins,
                                      float sh) {
            SizeType cnt = 0;
            for (const float m : margins) {
                cnt += m > sh ? 1 : 0;
            }
            return static_cast<double>(cnt) / static_cast<double>(n);
        };
        if (!has_floor) {
            auto margins = engine.h1_margins_above(sched, kPinCut, n, pin_seed);
            const SizeType required =
                std::clamp<SizeType>(static_cast<SizeType>(std::ceil(
                                         target * static_cast<double>(n))),
                                     1, n);
            const auto rank =
                margins.begin() + static_cast<std::ptrdiff_t>(n - required);
            std::ranges::nth_element(margins, rank);
            if (*rank > kPinCut) {
                applied_shift =
                    std::nextafter(*rank, std::numeric_limits<float>::lowest());
                if (is_interior) {
                    applied_shift = std::min(0.0F, applied_shift);
                }
                pd_bank = count_above(margins, applied_shift);
            } else {
                auto full     = get_pin_bank().margins(sched);
                applied_shift = shift_to_target(full, target);
                if (is_interior) {
                    applied_shift = std::min(0.0F, applied_shift);
                }
                pd_bank = count_above(full, applied_shift);
            }
            for (SizeType s = 0; s < nstages; ++s) {
                sched[s] += applied_shift;
            }
            return {applied_shift, pd_bank};
        }
        const auto& bank     = get_pin_bank();
        const bool lock_last = sched[nstages - 1] <= floor;
        std::vector<float> full_margins;
        if (!lock_last) {
            full_margins  = bank.margins(sched);
            applied_shift = shift_to_target(full_margins, target);
            if (is_interior) {
                applied_shift = std::min(0.0F, applied_shift);
            }
        }
        if (!lock_last && sched[nstages - 1] + applied_shift >= floor) {
            pd_bank = count_above(full_margins, applied_shift);
            for (SizeType s = 0; s < nstages; ++s) {
                sched[s] += applied_shift;
            }
            return {applied_shift, pd_bank};
        }
        sched[nstages - 1] = floor;
        applied_shift      = 0.0F;
        if (nstages > 1) {
            std::vector<float> probe = sched;
            probe[nstages - 1]       = std::numeric_limits<float>::lowest();
            auto margins             = bank.margins(probe);
            std::vector<float> last(nstages,
                                    std::numeric_limits<float>::lowest());
            last[nstages - 1] = floor;
            const auto above  = bank.margins(last);
            for (SizeType t = 0; t < n; ++t) {
                if (above[t] <= 0.0F) {
                    margins[t] = std::numeric_limits<float>::lowest();
                }
            }
            float shift = shift_to_target(margins, target);
            if (is_interior) {
                shift = std::min(0.0F, shift);
            }
            if (utils::is_finite(shift) &&
                shift > std::numeric_limits<float>::lowest() / 2.0F) {
                applied_shift = shift;
                for (SizeType s = 0; s + 1 < nstages; ++s) {
                    sched[s] += applied_shift;
                }
            }
            pd_bank = count_above(margins, applied_shift);
        } else {
            pd_bank = count_above(bank.margins(sched), 0.0F);
        }
        return {applied_shift, pd_bank};
    };

    auto [pin_shift, pd_base_pin] = pin_on_bank(g, interior);

    bool audit_ran      = false;
    bool audit_accepted = false;
    double audit_delta  = 0.0;
    double audit_se     = 0.0;
    double audit_eff_r  = 0.0;
    if (config.audit && config.start.empty() && !g_analytical.empty() &&
        nstages >= 2 && nnoise >= 2) {
        std::vector<float> ana_ref;
        if (interior) {
            ana_ref = analytical_start(signal, branching, search_pd,
                                       w_term);
            if (!ana_ref.empty()) {
                pin_to(ana_ref, search_pd);
            }
        } else {
            ana_ref = g_analytical;
        }
        if (!ana_ref.empty()) {
            const auto& g_desc_search = out.search_thresholds;
            const uint64_t prop_seed  = rng::derive_seed(seed, kNoiseProp);
            const auto prop_rank      = [&](const std::vector<float>& sched,
                                            double pd_s) {
                const double c = total_cost(
                    engine.evaluate_schedule(sched, kStartTrials, prop_seed, true)
                        .back(),
                    w_term);
                return free_pd ? (c / std::max(pd_s, 1e-9)) : c;
            };
            const double desc_prop_rk = prop_rank(g_desc_search, search_pd);
            std::vector<float> best_cand;
            double best_prop_rk = std::numeric_limits<double>::max();
            for (const float t_step : {0.25F, 0.5F, 1.0F}) {
                std::vector<float> cand(nstages);
                if (t_step >= 1.0F) {
                    cand = ana_ref;
                } else {
                    for (SizeType s = 0; s < nstages; ++s) {
                        cand[s] = g_desc_search[s] +
                                  (t_step * (ana_ref[s] - g_desc_search[s]));
                    }
                    const double p_pin = interior ? search_pd : target;
                    signal.pin_sd(cand, p_pin);
                    pin_to(cand, p_pin);
                }
                const double pd_c =
                    free_pd ? signal.pd(cand, signal.size()) : target;
                const double rk = prop_rank(cand, pd_c);
                if (rk < best_prop_rk) {
                    best_prop_rk = rk;
                    best_cand    = std::move(cand);
                }
            }
            float max_diff = 0.0F;
            for (SizeType s = 0; s < nstages; ++s) {
                max_diff = std::max(max_diff,
                                    std::abs(best_cand[s] - g_desc_search[s]));
            }
            if (max_diff >= 1e-3F && best_prop_rk < desc_prop_rk) {
                std::vector<float> g_cand      = best_cand;
                auto [cand_shift, pd_cand_pin] = pin_on_bank(g_cand, interior);
                const double r_ratio =
                    (!free_pd || !interior)
                        ? 1.0
                        : (pd_cand_pin / std::max(pd_base_pin, 1e-9));
                const auto audit = engine.paired_union_audit(
                    g, g_cand, r_ratio, w_term, nnoise,
                    rng::derive_seed(seed, kNoiseAudit));
                audit_ran   = true;
                audit_delta = audit.delta;
                audit_se =
                    std::sqrt(std::max({0.0, audit.v_hat, audit.v_root}));
                audit_eff_r = audit.eff_roots;
                audit_accepted =
                    (audit.delta + (kAuditKappa * audit_se) < 0.0) &&
                    (audit.eff_roots >= kAuditMinEffRoots) &&
                    (audit.max_root_share <= kAuditMaxRootShare);
                if (audit_accepted) {
                    g                     = std::move(g_cand);
                    pin_shift             = cand_shift;
                    pd_base_pin           = pd_cand_pin;
                    out.search_thresholds = std::move(best_cand);
                }
            }
        }
    }

    out.claimed_pd = pd_base_pin;
    if (config.report) {
        const SizeType cnt = engine.count_h1_survivors(
            g, n, rng::derive_seed(seed, kBankReport));
        out.claimed_pd = static_cast<double>(cnt) / static_cast<double>(n);
        out.eval_states =
            engine.evaluate_schedule(g, nnoise,
                                     rng::derive_seed(seed, kNoiseReport),
                                     /*h0_only=*/true);
        out.claimed_c    = total_cost(out.eval_states.back(), w_term);
        out.claimed_cost = out.claimed_pd > 0.0
                               ? (out.claimed_c / out.claimed_pd)
                               : std::numeric_limits<double>::max();
        out.peak_n       = peak_population(out.eval_states);
    }
    out.pd_se =
        std::sqrt(out.claimed_pd * (1.0 - out.claimed_pd) /
                  static_cast<double>(n));
    out.pd_trials = n;

    out.zscores.resize(nstages);
    for (SizeType s = 0; s < nstages; ++s) {
        out.zscores[s] = (mean[s] - g[s]) / sd[s];
    }
    if (!utils::all_finite(out.zscores)) {
        out.zscores.clear();
    }
    out.thresholds = std::move(g);
    out.diagnostics.emplace_back("descent_passes", static_cast<double>(ipass));
    out.diagnostics.emplace_back("descent_moves", static_cast<double>(nmoves));
    out.diagnostics.emplace_back("pin_shift", static_cast<double>(pin_shift));
    out.diagnostics.emplace_back("audit_ran", audit_ran ? 1.0 : 0.0);
    out.diagnostics.emplace_back("audit_accepted", audit_accepted ? 1.0 : 0.0);
    if (audit_ran) {
        out.diagnostics.emplace_back("audit_delta", audit_delta);
        out.diagnostics.emplace_back("audit_se", audit_se);
        out.diagnostics.emplace_back("audit_eff_roots", audit_eff_r);
    }
    out.delivery = (out.claimed_pd >= p)
                       ? Delivery::kMet
                       : (out.claimed_pd >= 0.9 * p ? Delivery::kWithinTolerance
                                                    : Delivery::kShort);

    const auto t_end = std::chrono::steady_clock::now();
    out.telemetry    = engine.telemetry();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
}

} // namespace dts
