#include "solvers/grid_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"

namespace dts {

float fap_threshold(double fap, double ntemplates) {
    if (!(fap > 0.0 && fap < 1.0 && ntemplates >= 1.0)) {
        throw std::invalid_argument("fap_threshold: invalid arguments");
    }
    const double tail = fap / ntemplates;
    double lo         = 0.0;
    double hi         = 40.0;
    for (int i = 0; i < 80; ++i) {
        const double x = 0.5 * (lo + hi);
        (0.5 * std::erfc(x / std::numbers::sqrt2) > tail ? lo : hi) = x;
    }
    return static_cast<float>(hi);
}

std::vector<float> resample_zscores(std::span<const float> zscores,
                                    SizeType nstages) {
    if (zscores.size() == nstages) {
        return {zscores.begin(), zscores.end()};
    }
    if (zscores.size() < 2 || nstages < 2) {
        return {};
    }
    std::vector<float> out(nstages);
    const double scale = static_cast<double>(zscores.size() - 1) /
                         static_cast<double>(nstages - 1);
    for (SizeType s = 0; s < nstages; ++s) {
        const double x = static_cast<double>(s) * scale;
        const auto k   = std::min(static_cast<SizeType>(x), zscores.size() - 2);
        const auto t   = static_cast<float>(x - static_cast<double>(k));
        out[s]         = zscores[k] + (t * (zscores[k + 1] - zscores[k]));
    }
    return out;
}

namespace solvers {

std::vector<float>
compute_thresholds(float snr_start, float snr_final, SizeType nthresholds) {
    if (nthresholds < 2) {
        throw std::invalid_argument("nthresholds must be >= 2");
    }
    std::vector<float> out(nthresholds);
    const float step =
        (snr_final - snr_start) / static_cast<float>(nthresholds - 1);
    for (SizeType i = 0; i < nthresholds; ++i) {
        out[i] = snr_start + (static_cast<float>(i) * step);
    }
    return out;
}

std::vector<float> compute_probs(SizeType nprobs, float prob_min) {
    if (nprobs < 2 || !(prob_min > 0.0F && prob_min < 1.0F)) {
        throw std::invalid_argument("compute_probs: invalid arguments");
    }
    std::vector<float> out(nprobs);
    const double log_min = std::log(static_cast<double>(prob_min));
    const double step    = -log_min / static_cast<double>(nprobs - 1);
    for (SizeType i = 0; i < nprobs; ++i) {
        out[i] = static_cast<float>(
            std::exp(log_min + (static_cast<double>(i) * step)));
    }
    out.back() = 1.0F;
    return out;
}

std::vector<float>
shared_probability_grid(float min_pd, SizeType n_above, SizeType max_below) {
    if (n_above < 2 || !(min_pd > 0.0F && min_pd < 1.0F)) {
        throw std::invalid_argument("shared_probability_grid: invalid args");
    }
    const double log_min = std::log(static_cast<double>(min_pd));
    const double step    = -log_min / static_cast<double>(n_above - 1);
    const auto below_raw =
        static_cast<SizeType>(std::floor(std::log(2.0) / step));
    const SizeType n_below = std::min(below_raw, max_below);

    std::vector<float> out;
    out.reserve(n_below + n_above);
    if (n_below > 0) {
        const double low_edge = log_min - (static_cast<double>(below_raw) * step);
        const double b_step   = (log_min - low_edge) / static_cast<double>(n_below);
        for (SizeType i = 0; i < n_below; ++i) {
            out.push_back(static_cast<float>(
                std::exp(low_edge + (static_cast<double>(i) * b_step))));
        }
    }
    for (SizeType i = 0; i < n_above; ++i) {
        out.push_back(static_cast<float>(
            std::exp(log_min + (static_cast<double>(i) * step))));
    }
    out.back() = 1.0F;
    return out;
}

std::vector<float> trials_scheme(std::span<const float> branching_pattern,
                                 SizeType trials_start,
                                 float min_trials) {
    const SizeType n = branching_pattern.size();
    std::vector<float> out(n);
    double cumul = static_cast<double>(trials_start);
    for (SizeType s = 0; s < n; ++s) {
        cumul *= static_cast<double>(branching_pattern[s]);
        const double n_eff = std::max(cumul, static_cast<double>(min_trials));
        out[s]             = fap_threshold(0.5, n_eff);
    }
    return out;
}

std::vector<float> guess_scheme(SizeType nstages,
                                float snr_bound,
                                std::span<const float> branching_pattern,
                                SizeType trials_start,
                                float min_trials) {
    const auto tr = trials_scheme(branching_pattern, trials_start, min_trials);
    std::vector<float> out(nstages);
    for (SizeType s = 0; s < nstages; ++s) {
        const float b =
            snr_bound * std::sqrt(static_cast<float>(s + 2) /
                                  static_cast<float>(nstages + 1));
        out[s] = std::min(b, tr[s]);
    }
    return out;
}

BeamBounds centred_beam(std::span<const float> guess_path,
                        float beam_width,
                        float snr_max) {
    BeamBounds out;
    out.lo.resize(guess_path.size());
    out.hi.resize(guess_path.size());
    for (SizeType s = 0; s < guess_path.size(); ++s) {
        out.lo[s] = std::max(0.0F, guess_path[s] - beam_width);
        out.hi[s] = std::min(snr_max, guess_path[s] + beam_width);
    }
    return out;
}

PilotStats compute_pilot_stats(std::span<const float> h1_scores,
                               SizeType ntrials,
                               SizeType nstages,
                               std::span<const float> branching_pattern,
                               SizeType trials_start,
                               float prob_min,
                               float eps) {
    PilotStats st;
    st.window.lo.resize(nstages);
    st.window.hi.resize(nstages);
    st.guess.resize(nstages);
    st.sigma.resize(nstages);

    const auto tr = trials_scheme(branching_pattern, trials_start);
    const double q_lo_p =
        std::clamp(static_cast<double>(eps * prob_min) /
                       static_cast<double>(nstages),
                   0.0, 1.0);
    const double q_hi_p =
        std::clamp(1.0 - (0.5 * static_cast<double>(prob_min)), 0.0, 1.0);
    const auto idx_lo = std::min(
        ntrials - 1,
        static_cast<SizeType>(q_lo_p * static_cast<double>(ntrials - 1)));
    const auto idx_hi = std::min(
        ntrials - 1,
        static_cast<SizeType>(q_hi_p * static_cast<double>(ntrials - 1)));
    const SizeType idx_med = ntrials / 2;

    std::vector<float> row(ntrials);
    const auto n_d = static_cast<double>(ntrials);
    for (SizeType s = 0; s < nstages; ++s) {
        const float* src = h1_scores.data() + (s * ntrials);
        std::copy_n(src, ntrials, row.data());
        double sum = 0.0;
        double sq  = 0.0;
        for (SizeType t = 0; t < ntrials; ++t) {
            const double v = row[t];
            sum += v;
            sq += v * v;
        }
        const double mu = sum / n_d;
        st.sigma[s] = static_cast<float>(
            std::sqrt(std::max((sq / n_d) - (mu * mu), 0.05 * 0.05)));
        std::ranges::sort(row);
        st.window.lo[s] = row[idx_lo];
        st.window.hi[s] = row[idx_hi];
        const float raw = std::min(row[idx_med], tr[s]);
        st.guess[s]     = std::clamp(raw, st.window.lo[s], st.window.hi[s]);
    }
    return st;
}

BeamBounds guided_beam(const BeamBounds& window,
                       std::span<const float> guess_path,
                       std::span<const float> sigma,
                       float width) {
    const SizeType m = guess_path.size();
    BeamBounds out;
    out.lo.resize(m);
    out.hi.resize(m);
    for (SizeType s = 0; s < m; ++s) {
        const float g = std::clamp(guess_path[s], window.lo[s], window.hi[s]);
        const float w = width * sigma[s];
        out.lo[s]     = std::max(window.lo[s], g - w);
        out.hi[s]     = std::min(window.hi[s], g + w);
    }
    return out;
}

std::vector<SizeType>
beam_indices(std::span<const float> thresholds, float lo, float hi) {
    std::vector<SizeType> idx;
    for (SizeType i = 0; i < thresholds.size(); ++i) {
        if (thresholds[i] >= lo && thresholds[i] <= hi) {
            idx.push_back(i);
        }
    }
    if (idx.empty() && !thresholds.empty()) {
        idx.push_back(find_nearest_index(thresholds, 0.5F * (lo + hi)));
    }
    return idx;
}

SizeType find_nearest_index(std::span<const float> sorted, float val) noexcept {
    if (sorted.empty()) {
        return 0;
    }
    auto it = std::ranges::lower_bound(sorted, val);
    if (it == sorted.begin()) {
        return 0;
    }
    if (it == sorted.end()) {
        return sorted.size() - 1;
    }
    const auto prev = it - 1;
    return (val - *prev <= *it - val)
               ? static_cast<SizeType>(prev - sorted.begin())
               : static_cast<SizeType>(it - sorted.begin());
}

IndexType find_lower_bin_index(std::span<const float> sorted,
                               float val) noexcept {
    if (sorted.empty() || val < sorted.front()) {
        return -1;
    }
    auto it = std::ranges::upper_bound(sorted, val);
    return static_cast<IndexType>((it - sorted.begin()) - 1);
}

std::vector<SizeType> find_neighbouring_indices(std::span<const SizeType> idx,
                                                SizeType target_idx,
                                                SizeType num) {
    if (idx.empty() || num == 0) {
        return {};
    }
    const SizeType n = idx.size();
    if (num >= n) {
        return {idx.begin(), idx.end()};
    }
    // Find nearest position in idx to target_idx
    SizeType pos  = 0;
    SizeType best = std::numeric_limits<SizeType>::max();
    for (SizeType i = 0; i < n; ++i) {
        const SizeType d = (idx[i] > target_idx) ? (idx[i] - target_idx)
                                                 : (target_idx - idx[i]);
        if (d < best) {
            best = d;
            pos  = i;
        }
    }
    SizeType start = (pos > num / 2) ? (pos - (num / 2)) : 0;
    if (start + num > n) {
        start = n - num;
    }
    return {idx.begin() + static_cast<std::ptrdiff_t>(start),
            idx.begin() + static_cast<std::ptrdiff_t>(start + num)};
}

double terminal_rank(const StageState& s, double w_terminal) noexcept {
    if (s.is_empty || !(s.success_h1_cumul > 0.0F)) {
        return std::numeric_limits<double>::max();
    }
    return total_cost(s, w_terminal) / static_cast<double>(s.success_h1_cumul);
}

SizeType best_terminal_cell(std::span<const StageState> states,
                            SizeType nstages,
                            SizeType nthresholds,
                            SizeType nprobs,
                            float min_pd,
                            double w_terminal) {
    const SizeType plane = nthresholds * nprobs;
    const SizeType base  = (nstages - 1) * plane;
    SizeType best_cell   = std::numeric_limits<SizeType>::max();
    double best_rk       = std::numeric_limits<double>::max();
    for (SizeType i = 0; i < plane; ++i) {
        const auto& st = states[base + i];
        if (!st.is_empty && st.success_h1_cumul >= min_pd) {
            const double rk = terminal_rank(st, w_terminal);
            if (rk < best_rk) {
                best_rk   = rk;
                best_cell = i;
            }
        }
    }
    return best_cell;
}

std::vector<float> backtrack_path(std::span<const StageState> states,
                                  std::span<const float> thresholds,
                                  std::span<const float> probs,
                                  SizeType nstages,
                                  SizeType nthresholds,
                                  SizeType nprobs,
                                  SizeType terminal_cell) {
    const auto st_path = backtrack_states(states, thresholds, probs, nstages,
                                          nthresholds, nprobs, terminal_cell);
    std::vector<float> path;
    path.reserve(st_path.size());
    for (const auto& s : st_path) {
        path.push_back(s.threshold);
    }
    return path;
}

std::vector<StageState> backtrack_states(std::span<const StageState> states,
                                         std::span<const float> thresholds,
                                         std::span<const float> probs,
                                         SizeType nstages,
                                         SizeType nthresholds,
                                         SizeType nprobs,
                                         SizeType terminal_cell) {
    if (terminal_cell == std::numeric_limits<SizeType>::max()) {
        return {};
    }
    const SizeType plane = nthresholds * nprobs;
    std::vector<StageState> path(nstages);
    SizeType cell = terminal_cell;
    for (SizeType s = nstages; s-- > 0;) {
        const auto& st = states[(s * plane) + cell];
        if (st.is_empty) {
            return {};
        }
        path[s] = st;
        if (s > 0) {
            const SizeType prev_t =
                find_nearest_index(thresholds, st.threshold_prev);
            const IndexType prev_p =
                find_lower_bin_index(probs, st.success_h1_cumul_prev);
            if (prev_p < 0) {
                return {};
            }
            cell = (prev_t * nprobs) + static_cast<SizeType>(prev_p);
        }
    }
    return path;
}

std::vector<float> cost_to_go_scheme(std::span<const StageState> states,
                                     std::span<const float> thresholds,
                                     std::span<const float> probs,
                                     SizeType nstages,
                                     SizeType nthresholds,
                                     SizeType nprobs,
                                     float pd_max_factor,
                                     SizeType half_window,
                                     double w_terminal) {
    if (nstages < 2 || probs.empty()) {
        return {};
    }
    const SizeType plane      = nthresholds * nprobs;
    const SizeType stage_last = (nstages - 1) * plane;
    const float pd_hi         = probs.front() * pd_max_factor;
    std::vector<std::vector<double>> log_h(nstages);
    for (SizeType iprob = 0; iprob < nprobs; ++iprob) {
        if (probs[iprob] >= pd_hi) {
            break;
        }
        SizeType best_cell = plane;
        double best_cost   = std::numeric_limits<double>::max();
        for (SizeType ith = 0; ith < nthresholds; ++ith) {
            const SizeType cell = (ith * nprobs) + iprob;
            const auto& term    = states[stage_last + cell];
            if (!term.is_empty && terminal_rank(term, w_terminal) < best_cost) {
                best_cost = terminal_rank(term, w_terminal);
                best_cell = cell;
            }
        }
        if (best_cell == plane) {
            continue;
        }
        const auto path = backtrack_states(states, thresholds, probs, nstages,
                                           nthresholds, nprobs, best_cell);
        if (path.size() != nstages) {
            continue;
        }
        const double c_final =
            w_terminal == 0.0
                ? static_cast<double>(path.back().complexity_cumul)
                : total_cost(path.back(), w_terminal);
        for (SizeType s = 0; s + 1 < nstages; ++s) {
            const double n = std::max(static_cast<double>(path[s].complexity),
                                      std::numeric_limits<double>::min());
            const double h =
                (c_final - static_cast<double>(path[s].complexity_cumul)) / n;
            log_h[s].push_back(std::log(std::max(h, 1e-3)));
        }
    }
    if (log_h.front().empty()) {
        return {};
    }
    const SizeType last = nstages - 1;
    std::vector<double> med(last);
    for (SizeType s = 0; s < last; ++s) {
        auto& v        = log_h[s];
        const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
        std::ranges::nth_element(v, mid);
        med[s] = *mid;
    }
    std::vector<float> out(nstages, 0.0F);
    for (SizeType s = 0; s < last; ++s) {
        const SizeType lo = s > half_window ? s - half_window : 0;
        const SizeType hi = std::min(last - 1, s + half_window);
        double sum        = 0.0;
        for (SizeType j = lo; j <= hi; ++j) {
            sum += med[j];
        }
        out[s] = static_cast<float>(
            std::exp(sum / static_cast<double>(hi - lo + 1)));
    }
    out[last] = static_cast<float>(w_terminal);
    return out;
}

float relax_schedule(std::vector<float>& thresholds,
                     const SignalBank& bank,
                     double target) {
    auto margins            = bank.margins(thresholds);
    const SizeType n        = margins.size();
    const SizeType required = std::clamp<SizeType>(
        static_cast<SizeType>(std::ceil(target * static_cast<double>(n))), 1, n);
    const auto rank =
        margins.begin() + static_cast<std::ptrdiff_t>(n - required);
    std::ranges::nth_element(margins, rank);
    const float shift = std::min(
        0.0F, std::nextafter(*rank, std::numeric_limits<float>::lowest()));
    if (shift < 0.0F) {
        for (float& th : thresholds) {
            th += shift;
        }
    }
    return shift;
}

std::pair<SizeType, SizeType> tighten_schedule(std::vector<float>& thresholds,
                                               const SignalBank& bank) {
    const auto margins = bank.margins(thresholds);
    const SizeType cnt = static_cast<SizeType>(
        std::ranges::count_if(margins, [](float m) { return m > 0.0F; }));
    SizeType tightened = 0;
    if (cnt == 0) {
        return {0, 0};
    }
    const auto minima = bank.survivor_minima(thresholds);
    for (SizeType s = 0; s < thresholds.size(); ++s) {
        const float bound =
            std::nextafter(minima[s], std::numeric_limits<float>::lowest());
        if (bound > thresholds[s]) {
            thresholds[s] = bound;
            ++tightened;
        }
    }
    return {tightened, cnt};
}

CpuFoldSim::CpuFoldSim(const BankEngine& engine)
    : prob(engine.problem()),
      nbins(engine.nbins()),
      nstages(engine.nstages()),
      bias_snr(engine.bias_snr()),
      profile(engine.profile().begin(), engine.profile().end()),
      widths(engine.widths().begin(), engine.widths().end()),
      wlse_priors(engine.wlse_priors().begin(), engine.wlse_priors().end()) {
    if (is_pulsar_mode(prob.score_mode)) {
        glrt = BoxcarGlrtScorer(nbins, widths);
        if (is_wlse_mode(prob.score_mode)) {
            wlse = BoxcarWlseScorer(nbins, widths, wlse_priors);
        }
    }
}

void CpuFoldSim::init_folds(std::vector<float>& out,
                            SizeType ntrials,
                            bool is_h1,
                            uint64_t seed,
                            uint32_t purpose,
                            uint32_t branch_tag) const {
    out.resize(ntrials * nbins);
    for (SizeType t = 0; t < ntrials; ++t) {
        auto gen = rng::make_keyed_pcg32(seed, purpose, 0U, 0U, branch_tag,
                                         static_cast<uint32_t>(t));
        float* dst = out.data() + (t * nbins);
        if (prob.score_mode == ScoreMode::kCw2F) {
            std::array<float, 4> z{};
            rng::NormalSampler::generate(gen, z, 0.0F, 1.0F);
            if (is_h1) {
                z[0] += bias_snr;
            }
            dst[0] = (z[0] * z[0]) + (z[1] * z[1]) + (z[2] * z[2]) +
                     (z[3] * z[3]);
        } else {
            rng::NormalSampler::generate(gen, std::span<float>(dst, nbins),
                                         0.0F, 1.0F);
            if (is_h1) {
                for (SizeType j = 0; j < nbins; ++j) {
                    dst[j] += profile[j] * bias_snr;
                }
            }
        }
    }
}

void CpuFoldSim::advance_and_score(const std::vector<float>& prev_folds,
                                   SizeType n_prev,
                                   std::vector<float>& out_folds,
                                   std::vector<float>& out_scores,
                                   SizeType ntrials,
                                   SizeType istage,
                                   bool is_h1,
                                   uint64_t seed,
                                   uint32_t purpose,
                                   uint32_t parent_tag,
                                   uint32_t target_tag,
                                   int nthreads) const {
    out_folds.resize(ntrials * nbins);
    out_scores.resize(ntrials);
    const auto stage_u = static_cast<uint32_t>(istage);
    const auto nprev_u = static_cast<uint32_t>(n_prev);

    for (SizeType t = 0; t < ntrials; ++t) {
        const auto tu = static_cast<uint32_t>(t);
        uint32_t src  = tu;
        if (tu >= nprev_u) {
            auto boot = rng::make_keyed_pcg32(seed, purpose + 1U, stage_u,
                                              parent_tag, target_tag, tu);
            const float u = rng::unit_interval(boot);
            src = std::min(static_cast<uint32_t>(u * static_cast<float>(nprev_u)),
                           nprev_u - 1U);
        }
        auto gen = rng::make_keyed_pcg32(seed, purpose, stage_u, parent_tag,
                                         target_tag, tu);
        const float* in_ptr = prev_folds.data() + (static_cast<SizeType>(src) * nbins);
        float* out_ptr      = out_folds.data() + (t * nbins);
        if (prob.score_mode == ScoreMode::kCw2F) {
            std::array<float, 4> z{};
            rng::NormalSampler::generate(gen, z, 0.0F, 1.0F);
            if (is_h1) {
                z[0] += bias_snr;
            }
            out_ptr[0] = in_ptr[0] + (z[0] * z[0]) + (z[1] * z[1]) +
                         (z[2] * z[2]) + (z[3] * z[3]);
        } else {
            rng::NormalSampler::generate(gen, std::span<float>(out_ptr, nbins),
                                         0.0F, 1.0F);
            const float sc = is_h1 ? bias_snr : 0.0F;
            for (SizeType j = 0; j < nbins; ++j) {
                out_ptr[j] += in_ptr[j] + (sc * profile[j]);
            }
        }
    }

    const float nseg_f = static_cast<float>(istage + 2);
    if (prob.score_mode == ScoreMode::kBoxcarGlrt) {
        glrt.score_batch(out_folds, out_scores, ntrials, std::sqrt(nseg_f),
                         nthreads);
    } else if (is_wlse_mode(prob.score_mode)) {
        const float tau = wlse_stage_tau(prob.snr_final, istage, nstages,
                                         prob.wlse_tau_scale);
        wlse.score_batch(out_folds, out_scores, ntrials, std::sqrt(nseg_f), tau,
                         nthreads);
    } else if (prob.score_mode == ScoreMode::kGaussian1D) {
        const float inv_sd = 1.0F / std::sqrt(nseg_f);
        for (SizeType t = 0; t < ntrials; ++t) {
            out_scores[t] = out_folds[t] * inv_sd;
        }
    } else {
        const float mean   = 4.0F * nseg_f;
        const float inv_sd = 1.0F / std::sqrt(8.0F * nseg_f);
        for (SizeType t = 0; t < ntrials; ++t) {
            out_scores[t] = (out_folds[t] - mean) * inv_sd;
        }
    }
}

SolverResult finalize_grid_solution(const BankEngine& engine,
                                    const std::string& solver_name,
                                    std::vector<float> search_thresholds,
                                    double search_c,
                                    double search_pd,
                                    SizeType solve_nbank,
                                    SizeType solve_nnoise,
                                    double solve_ms_so_far) {
    const auto t0    = std::chrono::steady_clock::now();
    const auto& prob = engine.problem();
    const double p   = static_cast<double>(prob.min_pd);
    const double w   = static_cast<double>(prob.w_terminal);
    const uint64_t seed = prob.seed;

    SolverResult out;
    out.solver_name       = solver_name;
    out.search_thresholds = search_thresholds;
    if (search_thresholds.empty()) {
        out.delivery           = Delivery::kNoPath;
        out.telemetry.solve_ms = solve_ms_so_far;
        return out;
    }

    const SizeType n = solve_nbank;
    const double target =
        std::min(1.0, p + (2.0 * std::sqrt(p * (1.0 - p) /
                                           static_cast<double>(n))));

    std::vector<float> best = std::move(search_thresholds);

    // Bank 1: relax + tighten
    const auto bank_sel =
        engine.make_signal_bank(n, rng::derive_seed(seed, 0x5A9E0001ULL));
    const float sh1 = relax_schedule(best, *bank_sel, target);
    const auto [tightened, surv1] = tighten_schedule(best, *bank_sel);
    out.diagnostics.emplace_back("initial_shift", static_cast<double>(sh1));
    out.diagnostics.emplace_back("tightened_stages",
                                 static_cast<double>(tightened));
    (void)surv1;

    // Bank 2: one-sided repair
    const uint64_t rep_seed = rng::derive_seed(seed, 0x5A9E0002ULL);
    auto margins = engine.h1_margins_above(best, -0.5F, n, rep_seed);
    const SizeType req = std::clamp<SizeType>(
        static_cast<SizeType>(std::ceil(target * static_cast<double>(n))), 1, n);
    const auto rk = margins.begin() + static_cast<std::ptrdiff_t>(n - req);
    std::ranges::nth_element(margins, rk);
    float rep_shift = 0.0F;
    if (*rk > -0.5F) {
        rep_shift = std::min(
            0.0F, std::nextafter(*rk, std::numeric_limits<float>::lowest()));
        if (rep_shift < 0.0F) {
            for (float& th : best) {
                th += rep_shift;
            }
        }
    } else {
        const auto bank_rep = engine.make_signal_bank(n, rep_seed);
        rep_shift           = relax_schedule(best, *bank_rep, target);
    }
    out.diagnostics.emplace_back("repair_shift", static_cast<double>(rep_shift));

    // Bank 3 + noise report (untouched by any choice)
    const SizeType cnt = engine.count_h1_survivors(
        best, n, rng::derive_seed(seed, 0x5A9E0003ULL));
    out.claimed_pd = static_cast<double>(cnt) / static_cast<double>(n);
    out.pd_se =
        std::sqrt(out.claimed_pd * (1.0 - out.claimed_pd) /
                  static_cast<double>(n));
    out.pd_trials = n;
    out.eval_states = engine.evaluate_schedule(
        best, solve_nnoise, rng::derive_seed(seed, 0x5A9E0004ULL),
        /*h0_only=*/true);
    out.claimed_c = total_cost(out.eval_states.back(), w);
    out.claimed_cost =
        out.claimed_pd > 0.0
            ? (out.claimed_c / out.claimed_pd)
            : std::numeric_limits<double>::max();
    double peak = 0.0;
    for (const auto& st : out.eval_states) {
        if (!st.is_empty) {
            peak = std::max(peak, static_cast<double>(st.complexity));
        }
    }
    out.peak_n     = peak;
    out.thresholds = std::move(best);
    out.diagnostics.emplace_back("search_c", search_c);
    out.diagnostics.emplace_back("search_pd", search_pd);
    out.delivery = (out.claimed_pd >= p)
                       ? Delivery::kMet
                       : (out.claimed_pd >= 0.9 * p ? Delivery::kWithinTolerance
                                                    : Delivery::kShort);

    const auto t1 = std::chrono::steady_clock::now();
    out.telemetry = engine.telemetry();
    out.telemetry.solve_ms =
        solve_ms_so_far +
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace solvers
} // namespace dts
