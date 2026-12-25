#pragma once

/**
 * @file double_boxcar.hpp
 * @brief Anchored same-width double-boxcar GLRT: partner grid shared by the
 * CPU and CUDA scorers, the static penalty c2(nbins) and the reference
 * amplitude of a penalized score.
 *
 * T = sqrt(max(Z1^2, S2 - c2)), with Z1 the best single boxcar and S2 the
 * 2-window ANOVA statistic of the best box of a width and the best
 * non-overlapping partner of the same width (2 w <= nbins / 2).
 */

#include <cstdint>
#include <span>

#include "dts/types.hpp"

namespace dts {

/// Stride of the partner start bins: max(1, min(w / 4, nbins / 64)) for
/// nbins >= 256, else every bin.
DTS_HD constexpr uint32_t double_partner_stride(uint32_t nbins,
                                                uint32_t w) noexcept {
    if (nbins < 256U) {
        return 1U;
    }
    const uint32_t a = w / 4U;
    const uint32_t b = nbins / 64U;
    const uint32_t m = (a < b) ? a : b;
    return (m > 1U) ? m : 1U;
}

/// Number of partner offsets 0, sp, 2 sp, ... plus always the last one,
/// arc - 1, where arc = nbins - 2 w + 1 >= 1 counts the partner starts.
DTS_HD constexpr uint32_t double_partner_count(uint32_t arc,
                                               uint32_t sp) noexcept {
    return ((arc - 1U + sp - 1U) / sp) + 1U;
}

/// The t-th partner offset, t < double_partner_count(arc, sp).
DTS_HD constexpr uint32_t
double_partner_offset(uint32_t t, uint32_t sp, uint32_t arc) noexcept {
    const uint32_t o = t * sp;
    return (o < arc - 1U) ? o : (arc - 1U);
}

/// Penalty c2(nbins) of the double-boxcar branch, from the calibrated
/// multi-stage (per-stage false-alarm quantile 0.1) table, linear in
/// log2(nbins). 0 when no width has a partner.
float lookup_double_c2(SizeType nbins,
                       std::span<const SizeType> widths) noexcept;

/// Noise-free single (Z1) and double (S2) scores of a unit-amplitude profile.
struct DoubleProfileScores {
    double z1{0.0};
    double s2{0.0};
};
DoubleProfileScores double_profile_scores(std::span<const float> profile,
                                          std::span<const SizeType> widths);

/// Amplitude at which the noise-free penalized score of @p profile equals
/// @p target_snr: min(t / Z1, sqrt((t^2 + c2) / S2)).
float double_boxcar_amplitude(std::span<const float> profile,
                              std::span<const SizeType> widths,
                              float target_snr,
                              float c2);

} // namespace dts
