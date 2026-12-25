#pragma once

/**
 * @file scorer.hpp
 * @brief Exact mirrored log-odds boxcar widths, erf profile generation, s0
 * normalization, WLSE priors/temperatures, and CPU homoscedastic scorers.
 *
 * Strictly 1-profile homoscedastic (matching the loki DTS kernels).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "dts/double_boxcar.hpp"
#include "dts/fast_math.hpp"
#include "dts/problem.hpp"
#include "dts/types.hpp"

namespace dts {

inline constexpr uint8_t kCanonNeedPos = 1U;
inline constexpr uint8_t kCanonNeedNeg = 2U;

struct CanonicalWidth {
    uint32_t k{1};      ///< canonical width in [1, nbins / 2]
    int32_t pos_iw{-1}; ///< index where widths[pos_iw] == k, or -1
    int32_t neg_iw{-1}; ///< index where widths[neg_iw] == nbins - k, or -1
    uint8_t flags{0};   ///< bitmask of kCanonNeedPos | kCanonNeedNeg
};

struct CanonicalWidthPlan {
    std::vector<CanonicalWidth> entries;
    SizeType max_k{1};
    bool has_wide{false};
};

/// Mirrored log-odds floor boxcar width generator, as in loki.
std::vector<SizeType>
generate_box_widths(SizeType nbins, double ducy_max, double wtsp);

/// Validate widths in [1, nbins - 1] and build canonical dual-extrema plan.
CanonicalWidthPlan build_canonical_widths(std::span<const SizeType> widths,
                                          SizeType nbins);

/// Bin-integrated wrapped Gaussian (erf) reference profile, L2-normalized.
void fill_erf_profile(std::span<float> profile,
                      SizeType nbins,
                      float ducy,
                      float center = 0.5F);

/// L2-normalized wrapped double-Gaussian test morphology (for 7-shape eval).
void fill_double_profile(std::span<float> profile,
                         SizeType nbins,
                         float ducy1,
                         float ducy2,
                         float sep,
                         float amp_ratio,
                         float center1 = 0.25F);

/// Noise-free centered boxcar S/N (s0) of a reference profile over widths.
float compute_profile_s0(std::span<const float> profile,
                         std::span<const SizeType> widths);

/// What the pulsar score modes simulate and score, derived from a problem.
struct SignalModel {
    std::vector<float> profile; ///< L2-normalized, nbins values
    std::vector<SizeType> widths;
    std::vector<float> wlse_priors; ///< WLSE modes only
    float s0{1.0F};
    float double_c2{0.0F}; ///< double-boxcar penalty (that mode only)
    float bias_snr{0.0F};  ///< profile amplitude added by every segment
};
SignalModel make_signal_model(const ThresholdProblem& problem);

/// The one-bin model of the scalar score modes. gaussian_1d: the segments'
/// mean. cw_2f: the root of their noncentrality, snr_final sqrt(8 / (M + 1)),
/// so that the standardized final score has mean snr_final.
SignalModel make_scalar_model(const ThresholdProblem& problem);

/// Per-segment amplitude of @p profile at which the noise-free score of all
/// nstages + 1 segments is @p target_snr.
float segment_bias(std::span<const float> profile,
                   std::span<const SizeType> widths,
                   ScoreMode mode,
                   float target_snr,
                   float double_c2,
                   SizeType nstages);

/// Per-segment amplitude of a pulse shape under test, at which its single
/// boxcar S/N over all nstages + 1 segments is @p target_snr. It does not
/// depend on the score mode, so that all modes are given the same pulse.
float custom_profile_bias(std::span<const float> profile,
                          std::span<const SizeType> widths,
                          float target_snr,
                          SizeType nstages);

/// Stage temperature tau_s = max(0.5, tau_scale * snr_ref * sqrt((s+2)/(M+1))).
float wlse_stage_tau(double snr_ref,
                     SizeType stage,
                     SizeType nstages,
                     double tau_scale = 1.0);

/// Normalized FP32 WLSE width priors aligned 1:1 with widths (oup4, ush6, or
/// custom).
std::vector<float> compute_wlse_priors(SizeType nbins,
                                       std::span<const SizeType> widths,
                                       ScoreMode mode,
                                       std::span<const float> custom_priors = {});

/// Compute red-noise PSD amplitude q such that the largest-width boxcar null
/// std equals target_sd under PSD(k) = 1 + q * k^-alpha.
float calibrate_red_noise_q(SizeType nbins,
                            SizeType max_width,
                            double alpha,
                            double target_sd);

/// Streaming 2-register WLSE accumulator shared by host scorers.
struct WlseAccumulator {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};

    void update(float snr, float prior, float tau) noexcept {
        if (!utils::is_finite(snr)) {
            snr = 0.0F;
        }
        all_zero = all_zero && (snr == 0.0F);
        if (!has_valid) {
            m_max     = snr;
            lse_acc   = prior;
            has_valid = true;
        } else if (snr > m_max) {
            lse_acc = (lse_acc * std::exp(tau * (m_max - snr))) + prior;
            m_max   = snr;
        } else {
            lse_acc += prior * std::exp(tau * (snr - m_max));
        }
    }

    [[nodiscard]] float finalize(float tau, bool single_width = false) const noexcept {
        if (!has_valid || all_zero) {
            return 0.0F;
        }
        if (single_width) {
            return m_max;
        }
        const float safe_acc =
            std::max(lse_acc, std::numeric_limits<float>::min());
        return m_max + (std::log(safe_acc) / tau);
    }
};

/// Centered circular homoscedastic boxcar GLRT scorer (CPU).
struct BoxcarGlrtScorer {
    struct Entry {
        uint32_t k{1};
        float hb{0.0F}; // h + b = sqrt(N / (k * (N - k)))
        float b{0.0F};  // b = sqrt(k / (N * (N - k)))
        uint8_t flags{0};
    };

    SizeType nbins{0};
    SizeType max_k{1};
    std::vector<Entry> entries;

    BoxcarGlrtScorer() = default;
    BoxcarGlrtScorer(SizeType nbins_in, std::span<const SizeType> widths);

    [[nodiscard]] float score_one(std::span<const float> x,
                                  float stdnoise,
                                  std::span<float> psum) const noexcept;

    void score_batch(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     float stdnoise,
                     int nthreads = 1) const;
};

/// Centered circular homoscedastic WLSE boxcar scorer (CPU).
struct BoxcarWlseScorer {
    struct Entry {
        uint32_t k{1};
        float hb{0.0F};
        float b{0.0F};
        float pi_pos{0.0F};
        float pi_neg{0.0F};
        uint8_t flags{0};
    };

    SizeType nbins{0};
    SizeType max_k{1};
    SizeType nwidths{0};
    std::vector<Entry> entries;

    BoxcarWlseScorer() = default;
    BoxcarWlseScorer(SizeType nbins_in,
                     std::span<const SizeType> widths,
                     std::span<const float> priors);

    [[nodiscard]] float score_one(std::span<const float> x,
                                  float stdnoise,
                                  float wlse_tau,
                                  std::span<float> psum) const noexcept;

    void score_batch(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     float stdnoise,
                     float wlse_tau,
                     int nthreads = 1) const;
};

/// Centered circular homoscedastic double-boxcar GLRT scorer (CPU).
struct DoubleBoxcarScorer {
    struct Entry {
        uint32_t k{1};
        float hb{0.0F};
        uint32_t stride{1}; ///< of the partner start bins
        uint8_t flags{0};
    };

    SizeType nbins{0};
    SizeType max_k{1};
    float c2{0.0F};
    std::vector<Entry> entries;

    DoubleBoxcarScorer() = default;
    DoubleBoxcarScorer(SizeType nbins_in,
                       std::span<const SizeType> widths,
                       float double_c2);

    [[nodiscard]] float score_one(std::span<const float> x,
                                  float stdnoise,
                                  std::span<float> psum) const noexcept;

    void score_batch(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     float stdnoise,
                     int nthreads = 1) const;
};

/// Score a batch of 1D profiles with any pulsar ScoreMode (exposed for parity
/// tests). The double-boxcar mode uses lookup_double_c2().
std::vector<float> score_profiles_cpu(std::span<const float> folds,
                                      SizeType nprofiles,
                                      SizeType nbins,
                                      std::span<const SizeType> widths,
                                      ScoreMode mode,
                                      float stdnoise = 1.0F,
                                      float wlse_tau = 1.0F,
                                      std::span<const float> wlse_priors = {},
                                      int nthreads = 1);

/// Score a batch of 1D profiles on CUDA (when DTS_ENABLE_CUDA=1).
std::vector<float> score_profiles_cuda(std::span<const float> folds,
                                       SizeType nprofiles,
                                       SizeType nbins,
                                       std::span<const SizeType> widths,
                                       ScoreMode mode,
                                       float stdnoise = 1.0F,
                                       float wlse_tau = 1.0F,
                                       std::span<const float> wlse_priors = {},
                                       bool wlse_sfu_exp = false,
                                       int device_id = 0);

} // namespace dts
