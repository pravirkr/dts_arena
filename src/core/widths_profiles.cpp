#include "dts/scorer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace dts {

std::vector<SizeType>
generate_box_widths(SizeType nbins, double ducy_max, double wtsp) {
    if (nbins < 2) {
        throw std::invalid_argument("generate_box_widths: nbins must be >= 2");
    }
    const SizeType max_allowed = nbins - 1;
    const auto raw_l           = static_cast<SizeType>(
        std::max(1.0, std::floor(ducy_max * static_cast<double>(nbins))));
    const SizeType l_cap = std::min(raw_l, max_allowed);
    const SizeType half  = nbins / 2;
    const SizeType cap   = std::min(l_cap, std::max<SizeType>(SizeType{1}, half));

    std::vector<SizeType> narrow = {1};
    const auto n                 = static_cast<double>(nbins);
    while (narrow.back() < cap) {
        const SizeType w_cur  = narrow.back();
        const auto w          = static_cast<double>(w_cur);
        const double denom    = n + ((wtsp - 1.0) * w);
        const double raw      = (denom > 0.0) ? ((wtsp * n * w) / denom)
                                              : static_cast<double>(w_cur + 1);
        const auto stepped    = static_cast<SizeType>(std::floor(raw));
        const SizeType next_w = std::max(w_cur + 1, stepped);
        narrow.push_back(std::min(next_w, cap));
    }

    if (l_cap <= half) {
        return narrow;
    }

    std::vector<SizeType> widths = narrow;
    widths.reserve(narrow.size() * 2);
    for (auto it = narrow.rbegin(); it != narrow.rend(); ++it) {
        const SizeType cw = nbins - *it;
        if (cw > half && cw <= l_cap && cw > widths.back()) {
            widths.push_back(cw);
        }
    }
    if (widths.back() < l_cap) {
        widths.push_back(l_cap);
    }
    return widths;
}

CanonicalWidthPlan build_canonical_widths(std::span<const SizeType> widths,
                                          SizeType nbins) {
    for (const SizeType w : widths) {
        if (w < 1 || w >= nbins) {
            throw std::invalid_argument(
                "boxcar widths must be in [1, nbins - 1]");
        }
    }
    CanonicalWidthPlan plan;
    const SizeType half = nbins / 2;
    plan.entries.reserve(widths.size());
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        const SizeType w   = widths[iw];
        const bool is_wide = w > half;
        const auto k       = static_cast<uint32_t>(is_wide ? (nbins - w) : w);
        plan.max_k         = std::max(plan.max_k, SizeType{k});
        plan.has_wide      = plan.has_wide || is_wide;
        auto it            = std::ranges::find_if(
            plan.entries, [k](const CanonicalWidth& e) { return e.k == k; });
        if (it == plan.entries.end()) {
            plan.entries.push_back(CanonicalWidth{
                .k      = k,
                .pos_iw = is_wide ? -1 : static_cast<int32_t>(iw),
                .neg_iw = is_wide ? static_cast<int32_t>(iw) : -1,
                .flags  = is_wide ? kCanonNeedNeg : kCanonNeedPos,
            });
        } else if (is_wide) {
            it->neg_iw = static_cast<int32_t>(iw);
            it->flags |= kCanonNeedNeg;
        } else {
            it->pos_iw = static_cast<int32_t>(iw);
            it->flags |= kCanonNeedPos;
        }
    }
    return plan;
}

void fill_erf_profile(std::span<float> profile,
                      SizeType nbins,
                      float ducy,
                      float center) {
    if (profile.size() < nbins || nbins == 0) {
        throw std::invalid_argument("fill_erf_profile: invalid size");
    }
    const double sigma =
        static_cast<double>(ducy) / (2.0 * std::sqrt(2.0 * std::numbers::ln10));
    const double inv_s2 = 1.0 / (sigma * std::sqrt(2.0));
    const double db     = 1.0 / static_cast<double>(nbins);
    std::vector<double> vals(nbins, 0.0);
    for (SizeType i = 0; i < nbins; ++i) {
        const double lo = static_cast<double>(i) * db;
        const double hi = lo + db;
        double acc      = 0.0;
        for (int wrap = -1; wrap <= 1; ++wrap) {
            const double c =
                static_cast<double>(center) + static_cast<double>(wrap);
            acc += 0.5 *
                   (std::erf((hi - c) * inv_s2) - std::erf((lo - c) * inv_s2));
        }
        vals[i] = acc;
    }
    double norm2 = 0.0;
    for (const double x : vals) {
        norm2 += x * x;
    }
    const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
    for (SizeType i = 0; i < nbins; ++i) {
        profile[i] = static_cast<float>(vals[i] * inv_norm);
    }
}

void fill_double_profile(std::span<float> profile,
                         SizeType nbins,
                         float ducy1,
                         float ducy2,
                         float sep,
                         float amp_ratio,
                         float center1) {
    if (profile.size() < nbins || nbins == 0) {
        throw std::invalid_argument("fill_double_profile: invalid size");
    }
    const double s1     = static_cast<double>(ducy1) /
                          (2.0 * std::sqrt(2.0 * std::numbers::ln10));
    const double s2     = static_cast<double>(ducy2) /
                          (2.0 * std::sqrt(2.0 * std::numbers::ln10));
    const double inv_s1 = 1.0 / (s1 * std::sqrt(2.0));
    const double inv_s2 = 1.0 / (s2 * std::sqrt(2.0));
    const double c1     = static_cast<double>(center1);
    const double c2     = std::fmod(c1 + static_cast<double>(sep), 1.0);
    const double db     = 1.0 / static_cast<double>(nbins);
    // Peak heights 1 and amp_ratio: the bin integral of A exp(-x^2 / (2 s^2))
    // is sqrt(2 pi) A s times the erf difference.
    const double scale1 = s1 * std::sqrt(2.0 * std::numbers::pi);
    const double scale2 =
        static_cast<double>(amp_ratio) * s2 * std::sqrt(2.0 * std::numbers::pi);

    std::vector<double> vals(nbins, 0.0);
    for (SizeType i = 0; i < nbins; ++i) {
        const double lo = static_cast<double>(i) * db;
        const double hi = lo + db;
        double acc1     = 0.0;
        double acc2     = 0.0;
        for (int wrap = -1; wrap <= 1; ++wrap) {
            const double w = static_cast<double>(wrap);
            acc1 += 0.5 * (std::erf((hi - (c1 + w)) * inv_s1) -
                           std::erf((lo - (c1 + w)) * inv_s1));
            acc2 += 0.5 * (std::erf((hi - (c2 + w)) * inv_s2) -
                           std::erf((lo - (c2 + w)) * inv_s2));
        }
        vals[i] = (scale1 * acc1) + (scale2 * acc2);
    }
    double norm2 = 0.0;
    for (const double x : vals) {
        norm2 += x * x;
    }
    const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
    for (SizeType i = 0; i < nbins; ++i) {
        profile[i] = static_cast<float>(vals[i] * inv_norm);
    }
}

float compute_profile_s0(std::span<const float> profile,
                         std::span<const SizeType> widths) {
    const SizeType n = profile.size();
    if (n < 2 || widths.empty()) {
        return 1.0F;
    }
    double sum = 0.0;
    for (const float x : profile) {
        sum += static_cast<double>(x);
    }
    const double mean = sum / static_cast<double>(n);
    std::vector<float> p_zm(n);
    for (SizeType i = 0; i < n; ++i) {
        p_zm[i] = static_cast<float>(static_cast<double>(profile[i]) - mean);
    }
    BoxcarGlrtScorer scorer(n, widths);
    std::vector<float> psum(n + scorer.max_k);
    const float s0 = scorer.score_one(p_zm, 1.0F, psum);
    return (s0 > 0.0F) ? s0 : 1.0F;
}

SignalModel make_signal_model(const ThresholdProblem& problem) {
    if (!is_pulsar_mode(problem.score_mode)) {
        throw std::invalid_argument(
            "make_signal_model: requires a pulsar ScoreMode");
    }
    SignalModel model;
    model.profile.assign(problem.nbins, 0.0F);
    if (!problem.custom_profile.empty()) {
        std::ranges::copy(problem.custom_profile, model.profile.begin());
    } else if (problem.double_profile.has_value()) {
        const auto& spec = *problem.double_profile;
        fill_double_profile(model.profile, problem.nbins, spec.ducy1,
                            spec.ducy2, spec.sep, spec.amp_ratio);
    } else {
        fill_erf_profile(model.profile, problem.nbins, problem.ref_ducy);
    }
    model.widths =
        generate_box_widths(problem.nbins, problem.ducy_max, problem.wtsp);
    model.s0 = compute_profile_s0(model.profile, model.widths);
    if (problem.score_mode == ScoreMode::kDoubleBoxcarGlrt) {
        model.double_c2 = lookup_double_c2(problem.nbins, model.widths);
    }
    if (is_wlse_mode(problem.score_mode)) {
        model.wlse_priors =
            compute_wlse_priors(problem.nbins, model.widths, problem.score_mode,
                                problem.wlse_priors);
    }
    model.bias_snr =
        segment_bias(model.profile, model.widths, problem.score_mode,
                     problem.snr_final, model.double_c2, problem.nstages());
    return model;
}

SignalModel make_scalar_model(const ThresholdProblem& problem) {
    SignalModel model;
    model.profile.assign(1, 1.0F);
    const auto nseg = static_cast<double>(problem.nstages() + 1);
    const auto snr  = static_cast<double>(problem.snr_final);
    model.bias_snr  = static_cast<float>(
        problem.score_mode == ScoreMode::kCw2F
             ? std::sqrt(snr * std::sqrt(8.0 / nseg))
             : snr / std::sqrt(nseg));
    return model;
}

float segment_bias(std::span<const float> profile,
                   std::span<const SizeType> widths,
                   ScoreMode mode,
                   float target_snr,
                   float double_c2,
                   SizeType nstages) {
    const float amplitude =
        mode == ScoreMode::kDoubleBoxcarGlrt
            ? double_boxcar_amplitude(profile, widths, target_snr, double_c2)
            : static_cast<float>(
                  static_cast<double>(target_snr) /
                  static_cast<double>(compute_profile_s0(profile, widths)));
    return amplitude / static_cast<float>(std::sqrt(nstages + 1));
}

float custom_profile_bias(std::span<const float> profile,
                          std::span<const SizeType> widths,
                          float target_snr,
                          SizeType nstages) {
    return segment_bias(profile, widths, ScoreMode::kBoxcarGlrt, target_snr,
                        0.0F, nstages);
}

namespace {

/// c2 at a per-stage false-alarm quantile of 0.1, by log2(nbins).
struct DoubleC2Node {
    double log2_nbins;
    float c2;
};
constexpr std::array<DoubleC2Node, 7> kDoubleC2Table = {{
    {4.0, 3.44F},
    {5.0, 4.56F},
    {6.0, 5.66F},
    {7.0, 6.80F},
    {8.0, 7.92F},
    {9.0, 9.14F},
    {10.0, 10.42F},
}};

} // namespace

float lookup_double_c2(SizeType nbins,
                       std::span<const SizeType> widths) noexcept {
    const bool has_pair = std::ranges::any_of(
        widths, [&](SizeType w) { return 2 * w <= nbins / 2; });
    if (!has_pair || nbins < 4) {
        return 0.0F;
    }
    const double x = std::log2(static_cast<double>(nbins));
    if (x <= kDoubleC2Table.front().log2_nbins) {
        return kDoubleC2Table.front().c2;
    }
    for (SizeType i = 1; i < kDoubleC2Table.size(); ++i) {
        const auto& lo = kDoubleC2Table[i - 1];
        const auto& hi = kDoubleC2Table[i];
        if (x <= hi.log2_nbins) {
            const double t =
                (x - lo.log2_nbins) / (hi.log2_nbins - lo.log2_nbins);
            return static_cast<float>(((1.0 - t) * static_cast<double>(lo.c2)) +
                                      (t * static_cast<double>(hi.c2)));
        }
    }
    return kDoubleC2Table.back().c2;
}

DoubleProfileScores double_profile_scores(std::span<const float> profile,
                                          std::span<const SizeType> widths) {
    const SizeType n = profile.size();
    double mean      = 0.0;
    for (const float x : profile) {
        mean += static_cast<double>(x);
    }
    mean /= static_cast<double>(n);
    std::vector<double> pc((2 * n) + 1, 0.0);
    for (SizeType i = 0; i < 2 * n; ++i) {
        pc[i + 1] = pc[i] + (static_cast<double>(profile[i % n]) - mean);
    }
    const auto n_d = static_cast<double>(n);
    DoubleProfileScores out;
    for (const auto& entry : build_canonical_widths(widths, n).entries) {
        const SizeType k  = entry.k;
        const auto k_d    = static_cast<double>(k);
        const double norm = std::sqrt(n_d / (k_d * (n_d - k_d)));
        double c1         = pc[k];
        double c_min      = pc[k];
        SizeType i_max    = 0;
        for (SizeType i = 1; i < n; ++i) {
            const double c = pc[i + k] - pc[i];
            if (c > c1) {
                c1    = c;
                i_max = i;
            }
            c_min = std::min(c_min, c);
        }
        if ((entry.flags & kCanonNeedNeg) != 0U) {
            out.z1 = std::max(out.z1, -c_min * norm);
        }
        if ((entry.flags & kCanonNeedPos) == 0U) {
            continue;
        }
        out.z1 = std::max(out.z1, c1 * norm);
        if (2 * k > n / 2) {
            continue;
        }
        const auto arc    = static_cast<uint32_t>(n - (2 * k) + 1);
        const uint32_t sp = double_partner_stride(static_cast<uint32_t>(n),
                                                  static_cast<uint32_t>(k));
        const double v0   = n_d - (2.0 * k_d);
        for (uint32_t t = 0; t < double_partner_count(arc, sp); ++t) {
            const SizeType j =
                (i_max + k + double_partner_offset(t, sp, arc)) % n;
            const double c2   = pc[j + k] - pc[j];
            const double csum = c1 + c2;
            // Both fitted amplitudes must be positive.
            if ((c1 * v0) + (csum * k_d) > 0.0 &&
                (c2 * v0) + (csum * k_d) > 0.0) {
                out.s2 = std::max(out.s2, (((c1 * c1) + (c2 * c2)) / k_d) +
                                              ((csum * csum) / v0));
            }
        }
    }
    return out;
}

float double_boxcar_amplitude(std::span<const float> profile,
                              std::span<const SizeType> widths,
                              float target_snr,
                              float c2) {
    const auto [z1, s2] = double_profile_scores(profile, widths);
    if (z1 <= 0.0 && s2 <= 0.0) {
        throw std::invalid_argument(
            "double_boxcar_amplitude: the reference profile has no positive "
            "single or double boxcar score (constant profile?)");
    }
    const auto t   = static_cast<double>(target_snr);
    double a       = z1 > 0.0 ? t / z1 : t;
    if (s2 > 0.0) {
        a = std::min(a, std::sqrt(((t * t) + static_cast<double>(c2)) / s2));
    }
    return static_cast<float>(a);
}

float wlse_stage_tau(double snr_ref,
                     SizeType stage,
                     SizeType nstages,
                     double tau_scale) {
    if (!utils::is_finite(snr_ref) || !(snr_ref > 0.0)) {
        throw std::invalid_argument(
            "wlse_stage_tau: snr_ref must be finite and positive");
    }
    if (!utils::is_finite(tau_scale) || !(tau_scale > 0.0)) {
        throw std::invalid_argument(
            "wlse_stage_tau: tau_scale must be finite and positive");
    }
    if (nstages == 0 || stage >= nstages) {
        throw std::invalid_argument(
            "wlse_stage_tau: stage must be in [0, nstages - 1]");
    }
    const double frac =
        static_cast<double>(stage + 2) / static_cast<double>(nstages + 1);
    const double tau = std::max(0.5, tau_scale * snr_ref * std::sqrt(frac));
    return static_cast<float>(tau);
}

std::vector<float> compute_wlse_priors(SizeType nbins,
                                       std::span<const SizeType> widths,
                                       ScoreMode mode,
                                       std::span<const float> custom_priors) {
    if (!is_wlse_mode(mode)) {
        throw std::invalid_argument(
            "compute_wlse_priors: requires a WLSE ScoreMode");
    }
    if (widths.empty()) {
        throw std::invalid_argument("compute_wlse_priors: widths is empty");
    }
    for (const SizeType w : widths) {
        if (w < 1 || w >= nbins) {
            throw std::invalid_argument(
                "compute_wlse_priors: widths must be in [1, nbins - 1]");
        }
    }
    const SizeType k = widths.size();

    auto finalize_f64 = [k](const std::vector<double>& u) {
        double sum = 0.0;
        for (const double v : u) {
            sum += v;
        }
        if (!utils::is_finite(sum) || !(sum > 0.0)) {
            throw std::invalid_argument(
                "compute_wlse_priors: prior sum must be finite and positive");
        }
        std::vector<float> out(k);
        constexpr float kMinNormal = std::numeric_limits<float>::min();
        for (SizeType i = 0; i < k; ++i) {
            const auto pf = static_cast<float>(u[i] / sum);
            if (!utils::is_finite(pf) || !(pf >= kMinNormal)) {
                throw std::invalid_argument(
                    "compute_wlse_priors: prior underflows normal FP32 range");
            }
            out[i] = pf;
        }
        return out;
    };

    if (!custom_priors.empty()) {
        if (custom_priors.size() != k) {
            throw std::invalid_argument(
                "compute_wlse_priors: custom_priors length must match widths");
        }
        std::vector<double> u(k);
        for (SizeType i = 0; i < k; ++i) {
            if (!utils::is_finite(custom_priors[i]) ||
                !(custom_priors[i] > 0.0F)) {
                throw std::invalid_argument(
                    "compute_wlse_priors: custom priors must be > 0");
            }
            u[i] = static_cast<double>(custom_priors[i]);
        }
        return finalize_f64(u);
    }

    if (k == 1) {
        return {1.0F};
    }

    std::vector<SizeType> order(k);
    std::iota(order.begin(), order.end(), SizeType{0});
    std::sort(order.begin(), order.end(), [&widths](SizeType a, SizeType b) {
        return widths[a] < widths[b];
    });
    for (SizeType i = 1; i < k; ++i) {
        if (widths[order[i]] == widths[order[i - 1]]) {
            throw std::invalid_argument(
                "compute_wlse_priors: duplicate widths are not allowed");
        }
    }

    const auto n_d = static_cast<double>(nbins);
    const auto rho = [n_d](SizeType w1, SizeType w2) noexcept -> double {
        const auto wlo = static_cast<double>(std::min(w1, w2));
        const auto whi = static_cast<double>(std::max(w1, w2));
        return std::sqrt((wlo * (n_d - whi)) / (whi * (n_d - wlo)));
    };

    std::vector<double> u_sorted(k, 0.0);
    if (mode == ScoreMode::kBoxcarWlseOup4) {
        std::vector<double> r(k - 1);
        for (SizeType i = 0; i + 1 < k; ++i) {
            const double c  = rho(widths[order[i]], widths[order[i + 1]]);
            const double c2 = c * c;
            r[i]            = c2 * c2;
        }
        u_sorted[0]     = 1.0 / (1.0 + r[0]);
        u_sorted[k - 1] = 1.0 / (1.0 + r[k - 2]);
        for (SizeType i = 1; i + 1 < k; ++i) {
            u_sorted[i] = (1.0 / (1.0 + r[i - 1])) + (1.0 / (1.0 + r[i])) - 1.0;
        }
    } else {
        for (SizeType i = 0; i < k; ++i) {
            const SizeType wi = widths[order[i]];
            double row_sum    = 0.0;
            for (SizeType j = 0; j < k; ++j) {
                const double c  = rho(wi, widths[order[j]]);
                const double c2 = c * c;
                row_sum += c2 * c2 * c2;
            }
            u_sorted[i] = 1.0 / row_sum;
        }
    }

    std::vector<double> u(k);
    for (SizeType i = 0; i < k; ++i) {
        u[order[i]] = u_sorted[i];
    }
    return finalize_f64(u);
}

float calibrate_red_noise_q(SizeType nbins,
                            SizeType max_width,
                            double alpha,
                            double target_sd) {
    if (nbins < 4 || max_width < 1 || max_width >= nbins || target_sd <= 1.0) {
        return 0.0F;
    }
    // Centered boxcar of width w has unit L2 norm; its DFT power at frequency
    // bin k in [1, N-1] is |H_k|^2 = (1 / (w * (1 - w/N))) * (sin(pi k w / N) / sin(pi k / N))^2 / N.
    // Under PSD(k) = 1 + q * min(k, N-k)^(-alpha), Var(Z) = 1 + q * sum_{k=1}^{N-1} |H_k|^2 * f_k^(-alpha).
    const auto n_d     = static_cast<double>(nbins);
    const auto w_d     = static_cast<double>(max_width);
    const double scale = 1.0 / (n_d * w_d * (1.0 - (w_d / n_d)));
    double excess      = 0.0;
    for (SizeType k = 1; k < nbins; ++k) {
        const SizeType fk = std::min(k, nbins - k);
        const double num  = std::sin(std::numbers::pi * static_cast<double>(k) *
                                     w_d / n_d);
        const double den  = std::sin(std::numbers::pi * static_cast<double>(k) /
                                     n_d);
        const double pwr  = scale * (num / den) * (num / den);
        excess += pwr * std::pow(static_cast<double>(fk), -alpha);
    }
    if (!(excess > 0.0)) {
        return 0.0F;
    }
    const double q = ((target_sd * target_sd) - 1.0) / excess;
    return static_cast<float>(std::max(0.0, q));
}

} // namespace dts
