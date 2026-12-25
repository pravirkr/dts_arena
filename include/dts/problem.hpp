#pragma once

/**
 * @file problem.hpp
 * @brief Clean, flat problem definition for DTS solvers and evaluators.
 *
 * Replaces loki's 34-kwarg facade and PIMPL with plain value structs.
 */

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "dts/fast_math.hpp"
#include "dts/types.hpp"

namespace dts {

/// Statistical score / domain model.
enum class ScoreMode : uint8_t {
    kBoxcarGlrt,       ///< Centered circular max boxcar GLRT (default pulsar)
    kDoubleBoxcarGlrt, ///< Boxcar GLRT + anchored same-width second boxcar
    kBoxcarWlseOup4, ///< Width-marginalised LSE with OU-precision-4 prior
    kBoxcarWlseUsh6, ///< Width-marginalised LSE with inverse-6th-power prior
    kGaussian1D,     ///< Exact 1D Gaussian random walk (matches dp1d optimum)
    kCw2F,           ///< Additive CW 2F noncentral chi^2_4 (standardized)
};

inline bool is_wlse_mode(ScoreMode m) noexcept {
    return m == ScoreMode::kBoxcarWlseOup4 || m == ScoreMode::kBoxcarWlseUsh6;
}

inline bool is_pulsar_mode(ScoreMode m) noexcept {
    return m == ScoreMode::kBoxcarGlrt || m == ScoreMode::kDoubleBoxcarGlrt ||
           is_wlse_mode(m);
}

inline ScoreMode score_mode_from_string(std::string_view s) {
    if (s == "boxcar_glrt" || s == "glrt") {
        return ScoreMode::kBoxcarGlrt;
    }
    if (s == "double_boxcar_glrt" || s == "double") {
        return ScoreMode::kDoubleBoxcarGlrt;
    }
    if (s == "boxcar_wlse_oup4" || s == "wlse_oup4" || s == "oup4") {
        return ScoreMode::kBoxcarWlseOup4;
    }
    if (s == "boxcar_wlse_ush6" || s == "wlse_ush6" || s == "ush6") {
        return ScoreMode::kBoxcarWlseUsh6;
    }
    if (s == "gaussian_1d" || s == "1d") {
        return ScoreMode::kGaussian1D;
    }
    if (s == "cw_2f" || s == "cw2f" || s == "chi2_4") {
        return ScoreMode::kCw2F;
    }
    throw std::invalid_argument(std::string("Unknown score_mode: ").append(s));
}

inline std::string score_mode_to_string(ScoreMode m) {
    switch (m) {
    case ScoreMode::kBoxcarGlrt:
        return "boxcar_glrt";
    case ScoreMode::kDoubleBoxcarGlrt:
        return "double_boxcar_glrt";
    case ScoreMode::kBoxcarWlseOup4:
        return "boxcar_wlse_oup4";
    case ScoreMode::kBoxcarWlseUsh6:
        return "boxcar_wlse_ush6";
    case ScoreMode::kGaussian1D:
        return "gaussian_1d";
    case ScoreMode::kCw2F:
        return "cw_2f";
    }
    return "unknown";
}

/// Detection probability constraint policy.
enum class PdPolicy : uint8_t {
    kPin,  ///< Minimize C subject to Pd = min_pd (+2 SE pin guard)
    kFree, ///< Minimize L = C / Pd subject to Pd >= min_pd (Dinkelbach)
};

inline PdPolicy pd_policy_from_string(std::string_view s) {
    if (s == "pin") {
        return PdPolicy::kPin;
    }
    if (s == "free") {
        return PdPolicy::kFree;
    }
    throw std::invalid_argument(std::string("Unknown pd_policy: ").append(s));
}

inline std::string pd_policy_to_string(PdPolicy p) {
    return p == PdPolicy::kFree ? "free" : "pin";
}

/// Double-Gaussian reference pulse: the first peak at phase 0.25, the second
/// @p sep later. Widths are FWTM duty cycles.
struct DoubleProfileSpec {
    float sep{0.5F};       ///< Phase separation of the peaks in (0, 1)
    float amp_ratio{1.0F}; ///< Second / first peak amplitude, > 0
    float ducy1{0.05F};    ///< First peak FWTM in (0, 1)
    float ducy2{0.05F};    ///< Second peak FWTM in (0, 1)

    void validate() const {
        const auto in_unit = [](float x) {
            return utils::is_finite(x) && x > 0.0F && x < 1.0F;
        };
        if (!in_unit(sep) || !in_unit(ducy1) || !in_unit(ducy2)) {
            throw std::invalid_argument(
                "DoubleProfileSpec: sep, ducy1 and ducy2 must be in (0, 1)");
        }
        if (!utils::is_finite(amp_ratio) || !(amp_ratio > 0.0F)) {
            throw std::invalid_argument(
                "DoubleProfileSpec: amp_ratio must be finite and > 0");
        }
    }
};

/// Complete specification of a DTS optimization or evaluation problem.
struct ThresholdProblem {
    /// Per-stage branching multipliers B_0 .. B_{M-1} (length M >= 1).
    std::vector<float> branching_pattern;

    /// Detection objective settings.
    float snr_final{10.0F};
    float min_pd{0.1F};
    float w_terminal{1.0F};
    PdPolicy pd_policy{PdPolicy::kPin};

    /// Pulsar profile & boxcar bank settings (used when is_pulsar_mode).
    SizeType nbins{64};
    float ref_ducy{0.1F};
    float ducy_max{0.3F};
    float wtsp{1.5F};

    /// Optional custom L2-normalized reference profile (length == nbins).
    /// When empty, uses bin-integrated wrapped Gaussian (erf) at ref_ducy.
    std::vector<float> custom_profile;

    /// Optional double-peaked reference profile, instead of ref_ducy's pulse.
    std::optional<DoubleProfileSpec> double_profile;

    /// Score model & WLSE overrides.
    ScoreMode score_mode{ScoreMode::kBoxcarGlrt};
    float wlse_tau_scale{1.0F};
    std::vector<float> wlse_priors; ///< Empty => analytic oup4/ush6 priors
    bool wlse_sfu_exp{false};       ///< CUDA opt-in __expf test arm

    /// Optional residual power-law red noise on segments: PSD(k) = 1 + q * k^-alpha.
    /// When red_noise_q == 0 (default), segments have white unit Gaussian noise.
    float red_noise_alpha{0.0F};
    float red_noise_q{0.0F};

    /// Reproducibility seed (never silently randomized unless caller picks one).
    uint64_t seed{7139ULL};

    [[nodiscard]] SizeType nstages() const noexcept {
        return branching_pattern.size();
    }

    void validate(SizeType min_stages = 1) const {
        if (branching_pattern.size() < min_stages) {
            throw std::invalid_argument(
                "ThresholdProblem: branching_pattern has too few stages");
        }
        if (!utils::all_finite(branching_pattern)) {
            throw std::invalid_argument(
                "ThresholdProblem: branching_pattern must be finite");
        }
        for (const float b : branching_pattern) {
            if (!(b > 0.0F)) {
                throw std::invalid_argument(
                    "ThresholdProblem: branching_pattern entries must be > 0");
            }
        }
        if (!utils::is_finite(snr_final) || !(snr_final > 0.1F)) {
            throw std::invalid_argument(
                "ThresholdProblem: snr_final must be finite and > 0.1");
        }
        if (!utils::is_finite(min_pd) || !(min_pd > 0.0F && min_pd < 1.0F)) {
            throw std::invalid_argument(
                "ThresholdProblem: min_pd must be in (0, 1)");
        }
        if (!utils::is_finite(w_terminal) || !(w_terminal >= 0.0F)) {
            throw std::invalid_argument(
                "ThresholdProblem: w_terminal must be finite and >= 0");
        }
        if (is_pulsar_mode(score_mode)) {
            if (nbins < 4 || nbins > 1024) {
                throw std::invalid_argument(
                    "ThresholdProblem: nbins must be in [4, 1024]");
            }
            if (!utils::is_finite(ref_ducy) ||
                !(ref_ducy > 0.0F && ref_ducy < 1.0F)) {
                throw std::invalid_argument(
                    "ThresholdProblem: ref_ducy must be in (0, 1)");
            }
            if (!utils::is_finite(ducy_max) ||
                !(ducy_max > 0.0F && ducy_max <= 1.0F)) {
                throw std::invalid_argument(
                    "ThresholdProblem: ducy_max must be in (0, 1]");
            }
            if (!utils::is_finite(wtsp) || !(wtsp >= 1.0F)) {
                throw std::invalid_argument(
                    "ThresholdProblem: wtsp must be >= 1.0");
            }
            if (!custom_profile.empty() && custom_profile.size() != nbins) {
                throw std::invalid_argument(
                    "ThresholdProblem: custom_profile length must equal nbins");
            }
            if (double_profile.has_value()) {
                if (!custom_profile.empty()) {
                    throw std::invalid_argument(
                        "ThresholdProblem: give custom_profile or "
                        "double_profile, not both");
                }
                double_profile->validate();
            }
        } else if (red_noise_q > 0.0F || !custom_profile.empty() ||
                   double_profile.has_value()) {
            throw std::invalid_argument(
                "ThresholdProblem: red_noise and reference profiles require a "
                "pulsar score_mode");
        }
        if (!utils::is_finite(wlse_tau_scale) || !(wlse_tau_scale > 0.0F)) {
            throw std::invalid_argument(
                "ThresholdProblem: wlse_tau_scale must be finite and > 0");
        }
        if (!is_wlse_mode(score_mode) &&
            (wlse_tau_scale != 1.0F || !wlse_priors.empty() || wlse_sfu_exp)) {
            throw std::invalid_argument(
                "ThresholdProblem: WLSE overrides require a WLSE score_mode");
        }
        for (const float p : wlse_priors) {
            if (!utils::is_finite(p) || !(p > 0.0F)) {
                throw std::invalid_argument(
                    "ThresholdProblem: wlse_priors entries must be > 0");
            }
        }
        if (!utils::is_finite(red_noise_q) || red_noise_q < 0.0F ||
            !utils::is_finite(red_noise_alpha) || red_noise_alpha < 0.0F) {
            throw std::invalid_argument(
                "ThresholdProblem: red_noise parameters must be finite and >= 0");
        }
    }
};

} // namespace dts
