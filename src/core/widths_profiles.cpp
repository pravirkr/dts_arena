#include "dts/scorer.hpp"

#include <algorithm>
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
    // Match peak heights 1.0 and amp_ratio (Gaussian density peak 1/(s*sqrt(2pi))
    // scaled by s so bin-integrated density matches EP_joint_pruning.md).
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
