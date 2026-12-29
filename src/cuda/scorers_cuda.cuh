#pragma once

/**
 * @file scorers_cuda.cuh
 * @brief CUDA DTS scorers and the stage kernels templated on them.
 *
 * Three scorer types advance one simulated trial by a segment and score it:
 *   - RegScorer<NB, WMAX>: single boxcar, NB in {32, 64, 128}, the prefix sum
 *     in registers;
 *   - GenericScorer<MAX_BINS, kWlse, kSfuExp>: any nbins <= MAX_BINS and
 *     pulsar score; a whole warp per trial from 128 bins on;
 *   - ScalarScorer: the one-bin mode gaussian_1d.
 *   - FstatScorer: the four-bin continuous-wave mode fstat.
 * They are compiled in scorers_{reg,generic}.cu; the engine reaches them only
 * through ScorerLaunch.
 */

#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <cuda/std/limits>
#include <cuda_runtime.h>

#include "cuda/device_rng.cuh"
#include "dts/double_boxcar.hpp"
#include "dts/problem.hpp"
#include "dts/types.hpp"

namespace dts::cuda {

inline constexpr uint32_t kBoxNeedPos = 1U;
inline constexpr uint32_t kBoxNeedNeg = 2U;

/// Canonical boxcar (w <= nbins / 2) with its normalisation:
///   width w:         ((h + b) max_diff - b total) / sigma
///   width nbins - w: (b total - (h + b) min_diff) / sigma
struct BoxWidth {
    uint32_t w{0};
    float hb{0.0F}; // h + b
    float b{0.0F};
    uint32_t flags{kBoxNeedPos}; // bitmask of kBoxNeedPos | kBoxNeedNeg
};
static_assert(sizeof(BoxWidth) == 16);

/// Parameters shared by every simulated trial of a stage.
struct TrialSimParams {
    const float* profile{nullptr};
    const float* normal_lut{nullptr};
    const BoxWidth* widths{nullptr};     // nwidths entries
    const BoxWidth* box_by_len{nullptr}; // by length, w == 0: not a width
    const float2* wlse_priors{nullptr};
    uint32_t nbins{0};
    uint32_t nbins_padded{0};
    uint32_t nwidths{0};
    uint32_t wlse_nwidths{0};
    float bias_snr{0.0F};
    float nseg{2.0F}; // segments in the fold after this stage
    float wlse_tau{1.0F};
    float double_c2{0.0F};
    uint64_t seed{0};
    uint8_t use_double{0};
    uint8_t use_philox{0};
};

// The scorers below take the inclusive prefix sum of one profile (prefix[i] =
// x[0] + ... + x[i], summed in order). With kLanes = 1 one thread scores the
// profile; with kLanes = 32 the lanes of a warp share the start bins and all
// return the score. They use only exactly rounded operations, so both give
// the same bits however the caller is compiled or inlined.

// Sum of the w bins from start bin j, circular.
__device__ __forceinline__ float
box_diff_from_prefix(const float* __restrict__ prefix,
                     float total_sum,
                     uint32_t nbins,
                     uint32_t j,
                     uint32_t w) {
    if (j == 0U) {
        return prefix[w - 1U];
    }
    if (j <= nbins - w) {
        return __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
    }
    return __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                     prefix[j + w - 1U - nbins]);
}

// Extrema of the box sums of one width over all circular start bins; i_max is
// the first start bin of the maximum.
struct BoxExtrema {
    float max{::cuda::std::numeric_limits<float>::lowest()};
    float min{::cuda::std::numeric_limits<float>::max()};
    uint32_t i_max{0xFFFFFFFFU};

    template <bool kMin, bool kArgmax>
    __device__ __forceinline__ void
    merge(float other_max, float other_min, uint32_t other_i) {
        if constexpr (kArgmax) {
            if (other_max > max || (other_max == max && other_i < i_max)) {
                max   = other_max;
                i_max = other_i;
            }
        } else {
            max = fmaxf(max, other_max);
        }
        if constexpr (kMin) {
            min = fminf(min, other_min);
        }
    }
};

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFU, x, offset));
    }
    return x;
}

template <uint32_t kLanes, bool kMin, bool kArgmax>
__device__ __forceinline__ BoxExtrema
box_extrema(const float* __restrict__ prefix,
            float total_sum,
            uint32_t nbins,
            uint32_t w,
            uint32_t lane) {
    BoxExtrema e;
    if (lane == 0U) {
        const float w0 = prefix[w - 1U];
        e              = BoxExtrema{w0, w0, 0U};
    }
    const uint32_t loop_limit = nbins - w;
    for (uint32_t j = 1U + lane; j <= loop_limit; j += kLanes) {
        const float diff = __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
        e.merge<kMin, kArgmax>(diff, diff, j);
    }
    for (uint32_t j = loop_limit + 1U + lane; j < nbins; j += kLanes) {
        const float diff = __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                                     prefix[j + w - 1U - nbins]);
        e.merge<kMin, kArgmax>(diff, diff, j);
    }
    if constexpr (kLanes > 1U) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            e.merge<kMin, kArgmax>(
                __shfl_xor_sync(0xFFFFFFFFU, e.max, offset),
                kMin ? __shfl_xor_sync(0xFFFFFFFFU, e.min, offset) : 0.0F,
                kArgmax ? __shfl_xor_sync(0xFFFFFFFFU, e.i_max, offset) : 0U);
        }
    }
    return e;
}

__device__ __forceinline__ float box_snr_pos(const BoxWidth& box,
                                             float max_diff,
                                             float total_sum,
                                             float inv_stdnoise) {
    return __fmul_rn(
        __fsub_rn(__fmul_rn(box.hb, max_diff), __fmul_rn(box.b, total_sum)),
        inv_stdnoise);
}
__device__ __forceinline__ float box_snr_neg(const BoxWidth& box,
                                             float min_diff,
                                             float total_sum,
                                             float inv_stdnoise) {
    return __fmul_rn(
        __fsub_rn(__fmul_rn(box.b, total_sum), __fmul_rn(box.hb, min_diff)),
        inv_stdnoise);
}

// Calls use(snr, iw, is_neg) for the S/N of every boxcar, widths in order.
template <uint32_t kLanes, typename F>
__device__ __forceinline__ void
for_each_box_snr(const float* __restrict__ prefix,
                 uint32_t nbins,
                 const BoxWidth* __restrict__ widths,
                 uint32_t nwidths,
                 float inv_stdnoise,
                 uint32_t lane,
                 F&& use) {
    const float total_sum = prefix[nbins - 1U];
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box = widths[iw];
        if ((box.flags & kBoxNeedNeg) == 0U) {
            const auto e = box_extrema<kLanes, false, false>(
                prefix, total_sum, nbins, box.w, lane);
            use(box_snr_pos(box, e.max, total_sum, inv_stdnoise), iw, false);
        } else {
            const auto e = box_extrema<kLanes, true, false>(prefix, total_sum,
                                                            nbins, box.w, lane);
            if ((box.flags & kBoxNeedPos) != 0U) {
                use(box_snr_pos(box, e.max, total_sum, inv_stdnoise), iw,
                    false);
            }
            use(box_snr_neg(box, e.min, total_sum, inv_stdnoise), iw, true);
        }
    }
}

// Double-boxcar GLRT: see dts/double_boxcar.hpp.
template <uint32_t kLanes>
__device__ __forceinline__ float
double_boxcar_snr_from_prefix(const float* __restrict__ prefix,
                              uint32_t nbins,
                              const BoxWidth* __restrict__ widths,
                              uint32_t nwidths,
                              float inv_stdnoise,
                              float double_c2,
                              uint32_t lane) {
    const float total_sum = prefix[nbins - 1U];
    const float mean      = __fdiv_rn(total_sum, static_cast<float>(nbins));
    const float inv_var   = __fmul_rn(inv_stdnoise, inv_stdnoise);

    float best_z1 = ::cuda::std::numeric_limits<float>::lowest();
    float best_s2 = 0.0F;
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box = widths[iw];
        const uint32_t w   = box.w;
        const float fw     = static_cast<float>(w);
        BoxExtrema e;
        if ((box.flags & kBoxNeedNeg) == 0U) {
            e = box_extrema<kLanes, false, true>(prefix, total_sum, nbins, w,
                                                 lane);
        } else {
            e = box_extrema<kLanes, true, true>(prefix, total_sum, nbins, w,
                                                lane);
            const float c_min = __fsub_rn(e.min, __fmul_rn(fw, mean));
            best_z1 = fmaxf(best_z1,
                            __fmul_rn(__fmul_rn(box.hb, -c_min), inv_stdnoise));
        }
        if ((box.flags & kBoxNeedPos) == 0U) {
            continue;
        }
        const float c1 = __fsub_rn(e.max, __fmul_rn(fw, mean));
        best_z1 =
            fmaxf(best_z1, __fmul_rn(__fmul_rn(box.hb, c1), inv_stdnoise));
        if (2U * w > nbins / 2U) {
            continue;
        }
        // The best box of the same width that does not overlap.
        const uint32_t sp    = double_partner_stride(nbins, w);
        const uint32_t arc   = nbins - (2U * w) + 1U;
        const uint32_t npart = double_partner_count(arc, sp);
        float c2_raw         = ::cuda::std::numeric_limits<float>::lowest();
        for (uint32_t t = lane; t < npart; t += kLanes) {
            uint32_t j = e.i_max + w + double_partner_offset(t, sp, arc);
            if (j >= nbins) {
                j -= nbins;
            }
            c2_raw = fmaxf(
                c2_raw, box_diff_from_prefix(prefix, total_sum, nbins, j, w));
        }
        if constexpr (kLanes > 1U) {
            c2_raw = warp_max(c2_raw);
        }
        const float c2   = __fsub_rn(c2_raw, __fmul_rn(fw, mean));
        const float fv0  = static_cast<float>(nbins - (2U * w));
        const float csum = __fadd_rn(c1, c2);
        if (__fadd_rn(__fmul_rn(c1, fv0), __fmul_rn(csum, fw)) > 0.0F &&
            __fadd_rn(__fmul_rn(c2, fv0), __fmul_rn(csum, fw)) > 0.0F) {
            const float s2 =
                __fmul_rn(__fadd_rn(__fdiv_rn(__fadd_rn(__fmul_rn(c1, c1),
                                                        __fmul_rn(c2, c2)),
                                              fw),
                                    __fdiv_rn(__fmul_rn(csum, csum), fv0)),
                          inv_var);
            best_s2 = fmaxf(best_s2, s2);
        }
    }
    const float z1_pos = fmaxf(0.0F, best_z1);
    const float d2_pen = __fsub_rn(best_s2, double_c2);
    return (d2_pen > __fmul_rn(z1_pos, z1_pos)) ? __fsqrt_rn(d2_pen) : z1_pos;
}

// Streaming WLSE accumulator with bit-level finite guards (safe under
// -use_fast_math). kSfuExp replaces expf by the hardware __expf.
template <bool kSfuExp> struct WlseDtsAccum {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};

    __device__ __forceinline__ static float exp_of(float x) noexcept {
        if constexpr (kSfuExp) {
            return __expf(x);
        } else {
            return expf(x);
        }
    }

    __device__ __forceinline__ void
    update(float snr, float prior, float tau) noexcept {
        if ((__float_as_uint(snr) & 0x7F800000U) == 0x7F800000U) {
            snr = 0.0F;
        }
        all_zero = all_zero && (snr == 0.0F);
        if (!has_valid) {
            m_max     = snr;
            lse_acc   = prior;
            has_valid = true;
        } else if (snr > m_max) {
            lse_acc = fmaf(lse_acc, exp_of(tau * (m_max - snr)), prior);
            m_max   = snr;
        } else {
            lse_acc = fmaf(prior, exp_of(tau * (snr - m_max)), lse_acc);
        }
    }

    __device__ __forceinline__ float
    finish(float tau, uint32_t logical_nwidths) const noexcept {
        if (!has_valid || all_zero) {
            return 0.0F;
        }
        if (logical_nwidths <= 1U) {
            return m_max;
        }
        const float safe_acc =
            fmaxf(lse_acc, ::cuda::std::numeric_limits<float>::min());
        return m_max + (logf(safe_acc) / tau);
    }
};

// Score of the fold whose prefix sum is @p prefix; see kLanes above.
template <uint32_t kLanes, bool kWlse, bool kSfuExp>
__device__ __forceinline__ float score_prefix(const float* __restrict__ prefix,
                                              const TrialSimParams& p,
                                              float inv_stdnoise,
                                              uint32_t lane) {
    if constexpr (kWlse) {
        // Lane 0 alone accumulates.
        WlseDtsAccum<kSfuExp> acc;
        for_each_box_snr<kLanes>(
            prefix, p.nbins, p.widths, p.nwidths, inv_stdnoise, lane,
            [&](float snr, uint32_t iw, bool is_neg) {
                if (lane == 0U) {
                    const float2 priors = p.wlse_priors[iw];
                    acc.update(snr, is_neg ? priors.y : priors.x, p.wlse_tau);
                }
            });
        const float score =
            (lane == 0U) ? acc.finish(p.wlse_tau, p.wlse_nwidths) : 0.0F;
        return (kLanes > 1U) ? __shfl_sync(0xFFFFFFFFU, score, 0) : score;
    } else {
        if (p.use_double != 0U) {
            return double_boxcar_snr_from_prefix<kLanes>(
                prefix, p.nbins, p.widths, p.nwidths, inv_stdnoise, p.double_c2,
                lane);
        }
        float max_snr = ::cuda::std::numeric_limits<float>::lowest();
        for_each_box_snr<kLanes>(
            prefix, p.nbins, p.widths, p.nwidths, inv_stdnoise, lane,
            [&](float snr, uint32_t, bool) { max_snr = fmaxf(max_snr, snr); });
        return max_snr;
    }
}

// Replaces the profile in shared memory @p sp4 by its prefix sum, summed in
// bin order by lane 0 of the calling warp.
__device__ __forceinline__ void
warp_prefix_sum(float4* sp4, uint32_t vec_count, uint32_t lane) {
    __syncwarp();
    if (lane == 0U) {
        float acc = 0.0F;
#pragma unroll 8
        for (uint32_t j = 0; j < vec_count; ++j) {
            const float4 out = sp4[j];
            float4 pref;
            acc    = (j == 0U) ? out.x : __fadd_rn(acc, out.x);
            pref.x = acc;
            acc    = __fadd_rn(acc, out.y);
            pref.y = acc;
            acc    = __fadd_rn(acc, out.z);
            pref.z = acc;
            acc    = __fadd_rn(acc, out.w);
            pref.w = acc;
            sp4[j] = pref;
        }
    }
    __syncwarp();
}

// The noise stream of the segment one trial gains in a stage.
struct TrialKey {
    uint32_t stage;
    uint32_t branch;
    uint32_t trial;

    __device__ __forceinline__ TrialNoiseStream
    stream(const TrialSimParams& p, uint32_t lane = 0U) const {
        return {p.seed, 2U,           stage, branch,
                trial,  p.normal_lut, 1.0F,  p.use_philox != 0U,
                lane};
    }
};

// The data of one simulated trial: out = in + noise + branch_scale * profile.
struct FoldStep {
    const float4* __restrict__ in;
    float4* __restrict__ out;
    const float4* __restrict__ profile;
    float branch_scale;

    __device__ __forceinline__ FoldStep(const float* in_row,
                                        float* out_row,
                                        const float* profile_row,
                                        float scale)
        : in(reinterpret_cast<const float4*>(in_row)),
          out(reinterpret_cast<float4*>(out_row)),
          profile(reinterpret_cast<const float4*>(profile_row)),
          branch_scale(scale) {}

    // Computes and stores bins [4 j, 4 j + 4). The loads come before the
    // noise, which hides their latency.
    __device__ __forceinline__ float4 operator()(uint32_t j,
                                                 TrialNoiseStream& rng) const {
        const float4 data  = in[j];
        const float4 prof  = profile[j];
        const float4 noise = rng.next4();
        const float4 sum =
            make_float4(fmaf(prof.x, branch_scale, noise.x + data.x),
                        fmaf(prof.y, branch_scale, noise.y + data.y),
                        fmaf(prof.z, branch_scale, noise.z + data.z),
                        fmaf(prof.w, branch_scale, noise.w + data.w));
        out[j] = sum;
        return sum;
    }
};

template <uint32_t NB, uint32_t WMAX> struct RegScorer {
    static_assert(NB % 4 == 0 && WMAX <= NB / 2);
    static constexpr bool kHasWarpRun = false;

    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        const TrialKey& key,
        const TrialSimParams& p) {
        float prefix[NB];
        {
            auto rng = key.stream(p);
            const FoldStep fold(in_row, out_row, p.profile, branch_scale);
#pragma unroll
            for (uint32_t j = 0; j < NB / 4; ++j) {
                const float4 out = fold(j, rng);
                prefix[(4 * j) + 0] =
                    (j == 0) ? out.x : prefix[(4 * j) - 1] + out.x;
                prefix[(4 * j) + 1] = prefix[(4 * j) + 0] + out.y;
                prefix[(4 * j) + 2] = prefix[(4 * j) + 1] + out.z;
                prefix[(4 * j) + 3] = prefix[(4 * j) + 2] + out.w;
            }
        }
        const float total_sum    = prefix[NB - 1];
        const float inv_stdnoise = __frsqrt_rn(p.nseg);
        float max_snr            = ::cuda::std::numeric_limits<float>::lowest();
        // W is a template argument, not a loop index: prefix[] is then only
        // indexed by constants and stays in registers (nvcc 12.4 gives a
        // WMAX = 64 loop a stack frame).
        const auto eval_width = [&]<uint32_t W>() __attribute__((
                                    always_inline)) {
            const BoxWidth box = p.box_by_len[W];
            if (box.w == 0) {
                return; // not a box width (uniform across the grid)
            }
            // box_extrema(), unrolled.
            const auto extrema =
                [&]<bool kMin>() __attribute__((always_inline)) {
                    BoxExtrema e{prefix[W - 1], prefix[W - 1], 0U};
#pragma unroll
                    for (uint32_t j = 1; j <= NB - W; ++j) {
                        const float diff = prefix[j + W - 1] - prefix[j - 1];
                        e.merge<kMin, false>(diff, diff, 0U);
                    }
#pragma unroll
                    for (uint32_t j = NB - W + 1; j < NB; ++j) {
                        const float diff = (total_sum - prefix[j - 1]) +
                                           prefix[j + W - 1 - NB];
                        e.merge<kMin, false>(diff, diff, 0U);
                    }
                    return e;
                };
            if ((box.flags & kBoxNeedNeg) == 0U) {
                const auto e = extrema.template operator()<false>();
                max_snr      = fmaxf(
                    max_snr, box_snr_pos(box, e.max, total_sum, inv_stdnoise));
            } else {
                const auto e = extrema.template operator()<true>();
                if ((box.flags & kBoxNeedPos) != 0U) {
                    max_snr = fmaxf(max_snr, box_snr_pos(box, e.max, total_sum,
                                                         inv_stdnoise));
                }
                max_snr = fmaxf(
                    max_snr, box_snr_neg(box, e.min, total_sum, inv_stdnoise));
            }
        };
        [&]<uint32_t... Is>(std::integer_sequence<uint32_t, Is...>) {
            (eval_width.template operator()<Is + 1U>(), ...);
        }(std::make_integer_sequence<uint32_t, WMAX>{});
        return max_snr;
    }
};

template <uint32_t MAX_BINS, bool kWlse = false, bool kSfuExp = false>
struct GenericScorer {
    static constexpr uint32_t kMaxBins = MAX_BINS;
    static constexpr bool kHasWarpRun  = MAX_BINS >= 128;

    /// One thread per trial, the prefix sum in local memory.
    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        const TrialKey& key,
        const TrialSimParams& p) {
        auto rng = key.stream(p);
        const FoldStep fold(in_row, out_row, p.profile, branch_scale);
        // Prefix sum built in bin order while the fold is generated.
        float prefix[MAX_BINS];
        float acc                = 0.0F;
        const uint32_t vec_count = p.nbins_padded / 4U;
#pragma unroll 4
        for (uint32_t j = 0; j < vec_count; ++j) {
            const float4 out    = fold(j, rng);
            acc                 = (j == 0U) ? out.x : acc + out.x;
            prefix[(4 * j) + 0] = acc;
            acc                 = acc + out.y;
            prefix[(4 * j) + 1] = acc;
            acc                 = acc + out.z;
            prefix[(4 * j) + 2] = acc;
            acc                 = acc + out.w;
            prefix[(4 * j) + 3] = acc;
        }
        return score_prefix<1U, kWlse, kSfuExp>(prefix, p, __frsqrt_rn(p.nseg),
                                                0U);
    }

    /// Warp-collaborative counterpart of run(), bit-identical to it: the
    /// lanes generate the fold in shared memory @p s_prefix (MAX_BINS floats
    /// of this warp, 16-byte aligned), lane 0 forms the prefix sum and all
    /// lanes scan the boxcars. No local memory.
    __device__ __forceinline__ static float
    run_warp(const float* __restrict__ in_row,
             float* __restrict__ out_row,
             float* __restrict__ s_prefix,
             float branch_scale,
             const TrialKey& key,
             const TrialSimParams& p) {
        const uint32_t lane      = threadIdx.x & 31U;
        const uint32_t vec_count = p.nbins_padded / 4U;
        auto* sp4                = reinterpret_cast<float4*>(s_prefix);
        auto rng                 = key.stream(p, lane);
        const FoldStep fold(in_row, out_row, p.profile, branch_scale);
        for (uint32_t j = lane; j < vec_count; j += 32U) {
            sp4[j] = fold(j, rng);
            rng.skip_other_lanes();
        }
        warp_prefix_sum(sp4, vec_count, lane);
        return score_prefix<32U, kWlse, kSfuExp>(s_prefix, p,
                                                 __frsqrt_rn(p.nseg), lane);
    }
};

/// gaussian_1d: bin 0 of a 4-float row.
struct ScalarScorer {
    static constexpr bool kHasWarpRun = false;

    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        const TrialKey& key,
        const TrialSimParams& p) {
        const float4 z = key.stream(p).next4();
        const float x  = in_row[0] + z.x + branch_scale;
        out_row[0]     = x;
        return x * __frsqrt_rn(p.nseg);
    }
};

/// fstat: sqrt(2F) = |x| / sqrt(n) of a 4-float row.
struct FstatScorer {
    static constexpr bool kHasWarpRun = false;

    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        const TrialKey& key,
        const TrialSimParams& p) {
        const float4 z  = key.stream(p).next4();
        const float4 in = *reinterpret_cast<const float4*>(in_row);
        const float4 x  = make_float4(in.x + z.x + branch_scale, in.y + z.y,
                                      in.z + z.z, in.w + z.w);
        *reinterpret_cast<float4*>(out_row) = x;
        const float s2 =
            fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
        return sqrtf(s2) * __frsqrt_rn(p.nseg);
    }
};

// Calls f.template operator()<Scorer>() with the fastest scorer that covers
// the problem.
template <typename F>
void dispatch_scorer(ScoreMode mode,
                     SizeType nbins,
                     SizeType nbins_padded,
                     SizeType wmax,
                     bool wlse_sfu_exp,
                     F&& f) {
    if (mode == ScoreMode::kGaussian1D) {
        return f.template operator()<ScalarScorer>();
    }
    if (mode == ScoreMode::kFstat) {
        return f.template operator()<FstatScorer>();
    }
    // The smallest GenericScorer that holds the padded fold.
    const auto generic = [&]<bool kWlse, bool kSfu>() {
        const auto try_size = [&]<uint32_t MAX_BINS>() {
            if (nbins_padded > MAX_BINS) {
                return false;
            }
            f.template operator()<GenericScorer<MAX_BINS, kWlse, kSfu>>();
            return true;
        };
        if (!(try_size.template operator()<32>() ||
              try_size.template operator()<64>() ||
              try_size.template operator()<128>() ||
              try_size.template operator()<256>() ||
              try_size.template operator()<512>() ||
              try_size.template operator()<1024>())) {
            throw std::runtime_error("dts::cuda: nbins exceeds 1024");
        }
    };
    if (is_wlse_mode(mode)) {
        return wlse_sfu_exp ? generic.template operator()<true, true>()
                            : generic.template operator()<true, false>();
    }
    // Register path: the smallest WMAX covering the widest box. Canonical
    // widths are at most NB / 2.
    const auto by_wmax = [&]<uint32_t NB>() {
        if constexpr (NB >= 128) {
            if (wmax > 32) {
                return f.template operator()<RegScorer<NB, 64>>();
            }
        }
        if constexpr (NB >= 64) {
            if (wmax > 16) {
                return f.template operator()<RegScorer<NB, 32>>();
            }
        }
        return f.template operator()<RegScorer<NB, 16>>();
    };
    if (mode == ScoreMode::kBoxcarGlrt && nbins == nbins_padded &&
        wmax <= nbins / 2) {
        switch (nbins) {
        case 32:
            return by_wmax.template operator()<32>();
        case 64:
            return by_wmax.template operator()<64>();
        case 128:
            return by_wmax.template operator()<128>();
        default:
            break;
        }
    }
    generic.template operator()<false, false>();
}

// The stage kernels give every row of a grid to one thread, or to one warp for
// the scorers with a warp path.
inline constexpr uint32_t kStageBlock = 256;
template <typename Scorer>
inline constexpr uint32_t kRowLanes = Scorer::kHasWarpRun ? 32U : 1U;

template <uint32_t kLanes> __device__ __forceinline__ uint64_t grid_row() {
    return (static_cast<uint64_t>(blockIdx.x) * (kStageBlock / kLanes)) +
           (threadIdx.x / kLanes);
}

/// Blocks that cover @p nrows rows.
template <uint32_t kLanes> dim3 stage_grid(uint32_t nrows) {
    constexpr uint32_t kRows = kStageBlock / kLanes;
    return dim3((nrows + kRows - 1U) / kRows);
}

template <typename Scorer>
__device__ __forceinline__ float run_row(const float* __restrict__ in_row,
                                         float* __restrict__ out_row,
                                         float branch_scale,
                                         const TrialKey& key,
                                         const TrialSimParams& p) {
    if constexpr (Scorer::kHasWarpRun) {
        // run_warp stores float4 into it: 16-byte alignment is required.
        __shared__ alignas(
            16) float s_prefix[(kStageBlock / 32U) * Scorer::kMaxBins];
        return Scorer::run_warp(in_row, out_row,
                                s_prefix +
                                    ((threadIdx.x / 32U) * Scorer::kMaxBins),
                                branch_scale, key, p);
    } else {
        return Scorer::run(in_row, out_row, branch_scale, key, p);
    }
}

/// The trials a buffer of folds holds, one row each: first_trial +
/// [0, ntrials) of the branches from first_branch (0: noise, 1: signal). The
/// random streams are those of the branch and trial, wherever the row is.
struct TrialBlock {
    uint32_t ntrials;
    uint32_t nbranches{1};
    uint32_t first_branch{0};
    uint32_t first_trial{0};

    __host__ __device__ uint32_t rows() const { return nbranches * ntrials; }
};

/// The row, of its branch, that slot @p slot continues: its own when the
/// first @p nsurv rows hold a survivor for it, else a uniform draw from them.
__device__ __forceinline__ uint32_t source_slot(const TrialSimParams& p,
                                                const TrialKey& key,
                                                uint32_t slot,
                                                uint32_t nsurv) {
    if (slot < nsurv) {
        return slot;
    }
    return survivor_slot(eval_uniform_dev(p.seed, 3U, key.stage, 0U, key.branch,
                                          key.trial, p.use_philox != 0U),
                         nsurv);
}

// Adds a segment to every trial and scores it. The first n_in[branch] rows of
// a branch survived the last stage.
template <typename Scorer>
__global__ void evaluate_stage_kernel(const float* __restrict__ in_folds,
                                      const uint32_t* __restrict__ n_in,
                                      float* __restrict__ out_folds,
                                      float* __restrict__ scores,
                                      TrialSimParams p,
                                      TrialBlock trials,
                                      uint32_t stage) {
    const uint32_t lane  = threadIdx.x % kRowLanes<Scorer>;
    const uint64_t row64 = grid_row<kRowLanes<Scorer>>();
    if (row64 >= trials.rows()) {
        return;
    }
    const auto row        = static_cast<uint32_t>(row64);
    const uint32_t irel   = row / trials.ntrials;
    const uint32_t slot   = row % trials.ntrials;
    const uint32_t branch = trials.first_branch + irel;
    const uint32_t nsurv  = n_in[branch];
    if (nsurv == 0U) {
        // An extinct branch stays extinct: no score passes a threshold.
        if (lane == 0U) {
            scores[row] = -FLT_MAX;
        }
        return;
    }
    const TrialKey key{stage, branch, trials.first_trial + slot};
    uint32_t src = lane == 0U ? source_slot(p, key, slot, nsurv) : 0U;
    if constexpr (Scorer::kHasWarpRun) {
        src = __shfl_sync(0xFFFFFFFFU, src, 0);
    }
    const uint64_t src_row =
        (static_cast<uint64_t>(irel) * trials.ntrials) + src;
    const float score =
        run_row<Scorer>(in_folds + (src_row * p.nbins_padded),
                        out_folds + (row64 * p.nbins_padded),
                        (branch == 1U) ? p.bias_snr : 0.0F, key, p);
    if (lane == 0U) {
        scores[row] = score;
    }
}

template <typename Scorer>
__global__ void
h1_pruned_stage_kernel(const float* __restrict__ in_folds,
                       float* __restrict__ out_folds,
                       const uint32_t* __restrict__ active_slot,
                       const uint32_t* __restrict__ active_trial,
                       float* __restrict__ margins,
                       uint8_t* __restrict__ keep,
                       TrialSimParams p,
                       uint32_t n_active,
                       uint32_t stage,
                       uint32_t trial_offset,
                       float threshold,
                       float min_margin) {
    const uint32_t lane = threadIdx.x % kRowLanes<Scorer>;
    const uint64_t k64  = grid_row<kRowLanes<Scorer>>();
    if (k64 >= n_active) {
        return;
    }
    const auto k         = static_cast<uint32_t>(k64);
    const uint32_t trial = trial_offset + active_trial[k];
    float prev_m         = (lane == 0U) ? margins[trial] : 0.0F;
    if constexpr (Scorer::kHasWarpRun) {
        prev_m = __shfl_sync(0xFFFFFFFFU, prev_m, 0);
    }
    if (prev_m <= min_margin) {
        if (lane == 0U) {
            keep[k] = 0U;
        }
        return;
    }
    const uint32_t slot_in = active_slot != nullptr ? active_slot[k] : k;
    const float score      = run_row<Scorer>(
        in_folds + (static_cast<uint64_t>(slot_in) * p.nbins_padded),
        out_folds + (k64 * p.nbins_padded), p.bias_snr,
        TrialKey{stage, 1U, trial}, p);
    if (lane == 0U) {
        const float m  = fminf(prev_m, score - threshold);
        margins[trial] = m;
        keep[k]        = (m > min_margin) ? uint8_t{1} : uint8_t{0};
    }
}

/// Host launchers of the kernels above.
template <typename Scorer> struct ScorerLaunch {
    static void evaluate_stage(cudaStream_t stream,
                               const float* in_folds,
                               const uint32_t* n_in,
                               float* out_folds,
                               float* scores,
                               const TrialSimParams& p,
                               const TrialBlock& trials,
                               uint32_t stage);

    static void h1_pruned_stage(cudaStream_t stream,
                                const float* in_folds,
                                float* out_folds,
                                const uint32_t* active_slot,
                                const uint32_t* active_trial,
                                float* margins,
                                uint8_t* keep,
                                const TrialSimParams& p,
                                uint32_t n_active,
                                uint32_t stage,
                                uint32_t trial_offset,
                                float threshold,
                                float min_margin);
};

template <typename Scorer>
void ScorerLaunch<Scorer>::evaluate_stage(cudaStream_t stream,
                                          const float* in_folds,
                                          const uint32_t* n_in,
                                          float* out_folds,
                                          float* scores,
                                          const TrialSimParams& p,
                                          const TrialBlock& trials,
                                          uint32_t stage) {
    evaluate_stage_kernel<Scorer>
        <<<stage_grid<kRowLanes<Scorer>>(trials.rows()), kStageBlock, 0,
           stream>>>(in_folds, n_in, out_folds, scores, p, trials, stage);
}

template <typename Scorer>
void ScorerLaunch<Scorer>::h1_pruned_stage(cudaStream_t stream,
                                           const float* in_folds,
                                           float* out_folds,
                                           const uint32_t* active_slot,
                                           const uint32_t* active_trial,
                                           float* margins,
                                           uint8_t* keep,
                                           const TrialSimParams& p,
                                           uint32_t n_active,
                                           uint32_t stage,
                                           uint32_t trial_offset,
                                           float threshold,
                                           float min_margin) {
    if (n_active == 0U) {
        return;
    }
    h1_pruned_stage_kernel<Scorer>
        <<<stage_grid<kRowLanes<Scorer>>(n_active), kStageBlock, 0, stream>>>(
            in_folds, out_folds, active_slot, active_trial, margins, keep, p,
            n_active, stage, trial_offset, threshold, min_margin);
}

extern template struct ScorerLaunch<RegScorer<32, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 16>>;
extern template struct ScorerLaunch<RegScorer<128, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 64>>;

extern template struct ScorerLaunch<ScalarScorer>;
extern template struct ScorerLaunch<FstatScorer>;

extern template struct ScorerLaunch<GenericScorer<32>>;
extern template struct ScorerLaunch<GenericScorer<64>>;
extern template struct ScorerLaunch<GenericScorer<128>>;
extern template struct ScorerLaunch<GenericScorer<256>>;
extern template struct ScorerLaunch<GenericScorer<512>>;
extern template struct ScorerLaunch<GenericScorer<1024>>;

extern template struct ScorerLaunch<GenericScorer<32, true, false>>;
extern template struct ScorerLaunch<GenericScorer<64, true, false>>;
extern template struct ScorerLaunch<GenericScorer<128, true, false>>;
extern template struct ScorerLaunch<GenericScorer<256, true, false>>;
extern template struct ScorerLaunch<GenericScorer<512, true, false>>;
extern template struct ScorerLaunch<GenericScorer<1024, true, false>>;

extern template struct ScorerLaunch<GenericScorer<32, true, true>>;
extern template struct ScorerLaunch<GenericScorer<64, true, true>>;
extern template struct ScorerLaunch<GenericScorer<128, true, true>>;
extern template struct ScorerLaunch<GenericScorer<256, true, true>>;
extern template struct ScorerLaunch<GenericScorer<512, true, true>>;
extern template struct ScorerLaunch<GenericScorer<1024, true, true>>;

} // namespace dts::cuda
