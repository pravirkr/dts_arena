#include "dts/scorer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dts {

namespace {

struct BoxcarTemplate {
    float h;
    float b;
};

// Out-of-line scalar template constants so -ffast-math never shifts constants
// between call sites.
[[gnu::noinline]] BoxcarTemplate boxcar_template(SizeType nbins,
                                                 SizeType w) noexcept {
    const float h = std::sqrt(static_cast<float>(nbins - w) /
                              static_cast<float>(nbins * w));
    return {.h = h,
            .b = static_cast<float>(w) * h / static_cast<float>(nbins - w)};
}

inline void circular_prefix_sum(const float* __restrict__ x,
                                float* __restrict__ out,
                                SizeType nbins,
                                SizeType nsum) noexcept {
    float acc = 0.0F;
    for (SizeType i = 0; i < nbins; ++i) {
        acc += x[i];
        out[i] = acc;
    }
    for (SizeType i = nbins; i < nsum; ++i) {
        acc += x[i - nbins];
        out[i] = acc;
    }
}

inline float diff_max(const float* __restrict__ x,
                      const float* __restrict__ y,
                      SizeType size) noexcept {
    float hi = std::numeric_limits<float>::lowest();
    for (SizeType i = 0; i < size; ++i) {
        hi = std::max(hi, x[i] - y[i]);
    }
    return hi;
}

inline std::pair<float, float> diff_min_max(const float* __restrict__ x,
                                            const float* __restrict__ y,
                                            SizeType size) noexcept {
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (SizeType i = 0; i < size; ++i) {
        const float d = x[i] - y[i];
        lo            = std::min(lo, d);
        hi            = std::max(hi, d);
    }
    return {lo, hi};
}

/// Prefix sums of @p x minus its mean, continued @p max_k bins past the end:
/// pc[i + k] - pc[i] is the sum of the k bins from i, wrapped.
inline void centred_prefix_sum(std::span<const float> x,
                               SizeType max_k,
                               std::span<float> pc) noexcept {
    const SizeType nb = x.size();
    float sum         = 0.0F;
    for (SizeType b = 0; b < nb; ++b) {
        sum += x[b];
    }
    const float mean = sum / static_cast<float>(nb);
    pc[0]            = 0.0F;
    for (SizeType b = 0; b < nb; ++b) {
        pc[b + 1] = pc[b] + (x[b] - mean);
    }
    for (SizeType b = 0; b < max_k; ++b) {
        pc[nb + b + 1] = pc[nb + b] + (x[b] - mean);
    }
}

/// scores[p] = score(profile p of @p folds, a scratch of @p nscratch floats).
template <typename Score>
void score_profiles(std::span<const float> folds,
                    std::span<float> scores,
                    SizeType nprofiles,
                    SizeType nbins,
                    SizeType nscratch,
                    [[maybe_unused]] int nthreads,
                    const Score& score) {
    const auto n = static_cast<std::int64_t>(nprofiles);
#if DTS_HAS_OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nprofiles >= 64)
#endif
    {
        std::vector<float> scratch(nscratch);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t p = 0; p < n; ++p) {
            const auto pu = static_cast<SizeType>(p);
            scores[pu]    = score(folds.subspan(pu * nbins, nbins), scratch);
        }
    }
}

} // namespace

BoxcarGlrtScorer::BoxcarGlrtScorer(SizeType nbins_in,
                                   std::span<const SizeType> widths)
    : nbins(nbins_in) {
    const auto plan = build_canonical_widths(widths, nbins_in);
    max_k           = plan.max_k;
    entries.reserve(plan.entries.size());
    for (const auto& e : plan.entries) {
        const auto [h, b] = boxcar_template(nbins_in, e.k);
        entries.push_back(Entry{
            .k     = e.k,
            .hb    = h + b,
            .b     = b,
            .flags = e.flags,
        });
    }
}

float BoxcarGlrtScorer::score_one(std::span<const float> x,
                                  float stdnoise,
                                  std::span<float> psum) const noexcept {
    const SizeType nb = nbins;
    circular_prefix_sum(x.data(), psum.data(), nb, nb + max_k);
    const float sum                    = psum[nb - 1];
    const float* __restrict__ psum_ptr = psum.data();
    const float inv_std                = 1.0F / stdnoise;

    float max_snr = std::numeric_limits<float>::lowest();
    for (const auto& entry : entries) {
        const float b_sum = entry.b * sum;
        if ((entry.flags & kCanonNeedNeg) == 0U) {
            const float dmax = diff_max(psum_ptr + entry.k, psum_ptr, nb);
            max_snr = std::max(max_snr, ((entry.hb * dmax) - b_sum) * inv_std);
        } else {
            const auto [dmin, dmax] =
                diff_min_max(psum_ptr + entry.k, psum_ptr, nb);
            if ((entry.flags & kCanonNeedPos) != 0U) {
                max_snr =
                    std::max(max_snr, ((entry.hb * dmax) - b_sum) * inv_std);
            }
            max_snr = std::max(max_snr, (b_sum - (entry.hb * dmin)) * inv_std);
        }
    }
    return max_snr;
}

void BoxcarGlrtScorer::score_batch(std::span<const float> folds,
                                   std::span<float> scores,
                                   SizeType nprofiles,
                                   float stdnoise,
                                   int nthreads) const {
    score_profiles(folds, scores, nprofiles, nbins, nbins + max_k, nthreads,
                   [&](std::span<const float> x, std::span<float> psum) {
                       return score_one(x, stdnoise, psum);
                   });
}

DoubleBoxcarScorer::DoubleBoxcarScorer(SizeType nbins_in,
                                       std::span<const SizeType> widths,
                                       float double_c2)
    : nbins(nbins_in),
      c2(double_c2) {
    const auto plan = build_canonical_widths(widths, nbins_in);
    max_k           = plan.max_k;
    entries.reserve(plan.entries.size());
    const auto n = static_cast<double>(nbins_in);
    for (const auto& e : plan.entries) {
        const auto k = static_cast<double>(e.k);
        entries.push_back(Entry{
            .k  = e.k,
            .hb = static_cast<float>(std::sqrt(n / (k * (n - k)))),
            .stride =
                double_partner_stride(static_cast<uint32_t>(nbins_in), e.k),
            .flags = e.flags,
        });
    }
}

float DoubleBoxcarScorer::score_one(std::span<const float> x,
                                    float stdnoise,
                                    std::span<float> pc) const noexcept {
    const SizeType nb = nbins;
    centred_prefix_sum(x, max_k, pc);

    const float inv_std = 1.0F / stdnoise;
    float best_z1       = std::numeric_limits<float>::lowest();
    float best_s2       = 0.0F;
    for (const auto& entry : entries) {
        const SizeType k = entry.k;
        float max_c      = pc[k] - pc[0];
        float min_c      = max_c;
        SizeType i_max   = 0;
        for (SizeType i = 1; i < nb; ++i) {
            const float cw = pc[i + k] - pc[i];
            if (cw > max_c) {
                max_c = cw;
                i_max = i;
            }
            min_c = cw < min_c ? cw : min_c;
        }
        if ((entry.flags & kCanonNeedNeg) != 0U) {
            best_z1 = std::max(best_z1, (-min_c * inv_std) * entry.hb);
        }
        if ((entry.flags & kCanonNeedPos) == 0U) {
            continue;
        }
        best_z1 = std::max(best_z1, (max_c * inv_std) * entry.hb);
        if (2 * k > nb / 2) {
            continue;
        }
        // The best box of the same width that does not overlap.
        const auto arc       = static_cast<uint32_t>(nb - (2 * k) + 1);
        const uint32_t npart = double_partner_count(arc, entry.stride);
        float c2_max         = std::numeric_limits<float>::lowest();
        for (uint32_t t = 0; t < npart; ++t) {
            SizeType j =
                i_max + k + double_partner_offset(t, entry.stride, arc);
            if (j >= nb) {
                j -= nb;
            }
            c2_max = std::max(c2_max, pc[j + k] - pc[j]);
        }
        const auto fk    = static_cast<float>(k);
        const auto fv0   = static_cast<float>(nb - (2 * k));
        const float csum = max_c + c2_max;
        if (((max_c * fv0) + (csum * fk)) > 0.0F &&
            ((c2_max * fv0) + (csum * fk)) > 0.0F) {
            const float s2 = ((((max_c * max_c) + (c2_max * c2_max)) / fk) +
                              ((csum * csum) / fv0)) *
                             (inv_std * inv_std);
            best_s2        = std::max(best_s2, s2);
        }
    }
    const float z1_pos = std::max(0.0F, best_z1);
    const float d2_pen = best_s2 - c2;
    return (d2_pen > z1_pos * z1_pos) ? std::sqrt(d2_pen) : z1_pos;
}

void DoubleBoxcarScorer::score_batch(std::span<const float> folds,
                                     std::span<float> scores,
                                     SizeType nprofiles,
                                     float stdnoise,
                                     int nthreads) const {
    score_profiles(folds, scores, nprofiles, nbins, nbins + max_k + 1, nthreads,
                   [&](std::span<const float> x, std::span<float> pc) {
                       return score_one(x, stdnoise, pc);
                   });
}

BoxcarWlseScorer::BoxcarWlseScorer(SizeType nbins_in,
                                   std::span<const SizeType> widths,
                                   std::span<const float> priors)
    : nbins(nbins_in),
      nwidths(widths.size()) {
    if (priors.size() != widths.size()) {
        throw std::invalid_argument(
            "BoxcarWlseScorer: priors length must match widths");
    }
    const auto plan = build_canonical_widths(widths, nbins_in);
    max_k           = plan.max_k;
    entries.reserve(plan.entries.size());
    const auto n = static_cast<double>(nbins_in);
    for (const auto& e : plan.entries) {
        const auto k       = static_cast<double>(e.k);
        const float b      = boxcar_template(nbins_in, e.k).b;
        const float pi_pos = ((e.flags & kCanonNeedPos) != 0U && e.pos_iw >= 0)
                                 ? priors[static_cast<SizeType>(e.pos_iw)]
                                 : 0.0F;
        const float pi_neg = ((e.flags & kCanonNeedNeg) != 0U && e.neg_iw >= 0)
                                 ? priors[static_cast<SizeType>(e.neg_iw)]
                                 : 0.0F;
        entries.push_back(Entry{
            .k      = e.k,
            .hb     = static_cast<float>(std::sqrt(n / (k * (n - k)))),
            .b      = b,
            .pi_pos = pi_pos,
            .pi_neg = pi_neg,
            .flags  = e.flags,
        });
    }
}

float BoxcarWlseScorer::score_one(std::span<const float> x,
                                  float stdnoise,
                                  float wlse_tau,
                                  std::span<float> pc) const noexcept {
    const SizeType nb = nbins;
    centred_prefix_sum(x, max_k, pc);

    const float inv_std = 1.0F / stdnoise;
    WlseAccumulator acc;
    for (const auto& entry : entries) {
        const SizeType k = entry.k;
        const float c0   = pc[k] - pc[0];
        if ((entry.flags & kCanonNeedNeg) == 0U) {
            float max_c = c0;
            for (SizeType i = 1; i < nb; ++i) {
                max_c = std::max(max_c, pc[i + k] - pc[i]);
            }
            const float z_pos = (max_c * inv_std) * entry.hb;
            acc.update(z_pos, entry.pi_pos, wlse_tau);
        } else {
            float max_c = c0;
            float min_c = c0;
            for (SizeType i = 1; i < nb; ++i) {
                const float cw = pc[i + k] - pc[i];
                max_c          = std::max(max_c, cw);
                min_c          = std::min(min_c, cw);
            }
            if ((entry.flags & kCanonNeedPos) != 0U) {
                const float z_pos = (max_c * inv_std) * entry.hb;
                acc.update(z_pos, entry.pi_pos, wlse_tau);
            }
            const float z_neg = (-min_c * inv_std) * entry.hb;
            acc.update(z_neg, entry.pi_neg, wlse_tau);
        }
    }
    return acc.finalize(wlse_tau, nwidths <= 1);
}

void BoxcarWlseScorer::score_batch(std::span<const float> folds,
                                   std::span<float> scores,
                                   SizeType nprofiles,
                                   float stdnoise,
                                   float wlse_tau,
                                   int nthreads) const {
    score_profiles(folds, scores, nprofiles, nbins, nbins + max_k + 1, nthreads,
                   [&](std::span<const float> x, std::span<float> pc) {
                       return score_one(x, stdnoise, wlse_tau, pc);
                   });
}

std::vector<float> score_profiles_cpu(std::span<const float> folds,
                                      SizeType nprofiles,
                                      SizeType nbins,
                                      std::span<const SizeType> widths,
                                      ScoreMode mode,
                                      float stdnoise,
                                      float wlse_tau,
                                      std::span<const float> wlse_priors,
                                      int nthreads) {
    if (folds.size() != nprofiles * nbins) {
        throw std::invalid_argument(
            "score_profiles_cpu: folds size must equal nprofiles * nbins");
    }
    std::vector<float> scores(nprofiles, 0.0F);
    if (mode == ScoreMode::kBoxcarGlrt) {
        BoxcarGlrtScorer scorer(nbins, widths);
        scorer.score_batch(folds, scores, nprofiles, stdnoise, nthreads);
    } else if (mode == ScoreMode::kDoubleBoxcarGlrt) {
        const DoubleBoxcarScorer scorer(nbins, widths,
                                        lookup_double_c2(nbins, widths));
        scorer.score_batch(folds, scores, nprofiles, stdnoise, nthreads);
    } else if (is_wlse_mode(mode)) {
        const auto priors =
            compute_wlse_priors(nbins, widths, mode, wlse_priors);
        BoxcarWlseScorer scorer(nbins, widths, priors);
        scorer.score_batch(folds, scores, nprofiles, stdnoise, wlse_tau,
                           nthreads);
    } else {
        throw std::invalid_argument(
            "score_profiles_cpu: requires a pulsar ScoreMode");
    }
    return scores;
}

#if !DTS_ENABLE_CUDA
std::vector<float> score_profiles_cuda(std::span<const float>,
                                       SizeType,
                                       SizeType,
                                       std::span<const SizeType>,
                                       ScoreMode,
                                       float,
                                       float,
                                       std::span<const float>,
                                       bool,
                                       int) {
    throw std::runtime_error(
        "score_profiles_cuda: built without CUDA support (DTS_CUDA=OFF)");
}
#endif

} // namespace dts
