#pragma once

/**
 * @file scorers_cuda.cuh
 * @brief Lean CUDA DTS scorers & evaluation kernels:
 *   - RegScorer<NB, WMAX> (6 reachable specializations; prunes <32,32> & <64,64>)
 *   - GenericScorer<MAX_BINS, kWlse, kSfuExp> with warp-collaborative run_warp
 *     for MAX_BINS >= 128 (0 B local/stack spills up to nbins = 1024).
 *   - Strictly 1-profile homoscedastic (boxcar_glrt + WLSE with exact expf or
 *     opt-in SFU __expf arm).
 */

#include <cfloat>
#include <cstdint>
#include <cuda/std/limits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

#include "dts/types.hpp"
#include "cuda/device_rng.cuh"

namespace dts::cuda {

inline constexpr uint32_t kBoxNeedPos = 1U;
inline constexpr uint32_t kBoxNeedNeg = 2U;

struct BoxWidth {
    uint32_t w{0};
    float hb{0.0F};
    float b{0.0F};
    uint32_t flags{kBoxNeedPos};
};
static_assert(sizeof(BoxWidth) == 16);

struct TrialSimParams {
    const float* profile{nullptr};
    const float* normal_lut{nullptr};
    const BoxWidth* widths{nullptr};
    const BoxWidth* box_by_len{nullptr};
    const float2* wlse_priors{nullptr};
    uint32_t nbins{0};
    uint32_t nbins_padded{0};
    uint32_t nwidths{0};
    uint32_t wlse_nwidths{0};
    float bias_snr{0.0F};
    float var_in{1.0F};
    float var_add{1.0F};
    float wlse_tau{1.0F};
    uint64_t seed{0};
    uint8_t use_philox{0};
};

__device__ __forceinline__ float inv_stdnoise_of(float var_in, float var_add) {
    return __frsqrt_rn(__fadd_rn(var_in, var_add));
}

template <bool kSfuExp>
__device__ __forceinline__ float wlse_exp(float x) noexcept {
    if constexpr (kSfuExp) {
        return __expf(x);
    }
    return expf(x);
}

template <bool kSfuExp> struct WlseDtsAccum {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};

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
            lse_acc = fmaf(lse_acc, wlse_exp<kSfuExp>(tau * (m_max - snr)), prior);
            m_max   = snr;
        } else {
            lse_acc = fmaf(prior, wlse_exp<kSfuExp>(tau * (snr - m_max)), lse_acc);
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

__device__ __forceinline__ float
max_boxcar_snr_from_prefix(const float* __restrict__ prefix,
                           uint32_t nbins,
                           const BoxWidth* __restrict__ widths,
                           uint32_t nwidths,
                           float inv_stdnoise) {
    const float total_sum = prefix[nbins - 1U];
    float max_snr         = ::cuda::std::numeric_limits<float>::lowest();
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box        = widths[iw];
        const uint32_t w          = box.w;
        const uint32_t loop_limit = nbins - w;
        if ((box.flags & kBoxNeedNeg) == 0U) {
            float max_diff = prefix[w - 1U];
            for (uint32_t j = 1U; j <= loop_limit; ++j) {
                max_diff =
                    fmaxf(max_diff, __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]));
            }
            for (uint32_t j = loop_limit + 1U; j < nbins; ++j) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                              prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
            }
            const float snr = __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                                  __fmul_rn(box.b, total_sum)),
                                        inv_stdnoise);
            max_snr         = fmaxf(max_snr, snr);
        } else {
            const float w0 = prefix[w - 1U];
            float max_diff = w0;
            float min_diff = w0;
            for (uint32_t j = 1U; j <= loop_limit; ++j) {
                const float diff = __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
                max_diff         = fmaxf(max_diff, diff);
                min_diff         = fminf(min_diff, diff);
            }
            for (uint32_t j = loop_limit + 1U; j < nbins; ++j) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                              prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
                min_diff = fminf(min_diff, diff);
            }
            if ((box.flags & kBoxNeedPos) != 0U) {
                const float snr_pos =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                        __fmul_rn(box.b, total_sum)),
                              inv_stdnoise);
                max_snr = fmaxf(max_snr, snr_pos);
            }
            const float snr_neg =
                __fmul_rn(__fsub_rn(__fmul_rn(box.b, total_sum),
                                    __fmul_rn(box.hb, min_diff)),
                          inv_stdnoise);
            max_snr = fmaxf(max_snr, snr_neg);
        }
    }
    return max_snr;
}

template <bool kSfuExp>
__device__ __forceinline__ float
wlse_boxcar_snr_from_prefix(const float* __restrict__ prefix,
                            uint32_t nbins,
                            const BoxWidth* __restrict__ widths,
                            const float2* __restrict__ wlse_priors,
                            uint32_t nwidths,
                            float inv_stdnoise,
                            float wlse_tau,
                            uint32_t wlse_nwidths) {
    const float total_sum = prefix[nbins - 1U];
    WlseDtsAccum<kSfuExp> acc;
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box        = widths[iw];
        const float2 priors       = wlse_priors[iw];
        const uint32_t w          = box.w;
        const uint32_t loop_limit = nbins - w;
        if ((box.flags & kBoxNeedNeg) == 0U) {
            float max_diff = prefix[w - 1U];
            for (uint32_t j = 1U; j <= loop_limit; ++j) {
                max_diff =
                    fmaxf(max_diff, __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]));
            }
            for (uint32_t j = loop_limit + 1U; j < nbins; ++j) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                              prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
            }
            const float snr = __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                                  __fmul_rn(box.b, total_sum)),
                                        inv_stdnoise);
            acc.update(snr, priors.x, wlse_tau);
        } else {
            const float w0 = prefix[w - 1U];
            float max_diff = w0;
            float min_diff = w0;
            for (uint32_t j = 1U; j <= loop_limit; ++j) {
                const float diff = __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
                max_diff         = fmaxf(max_diff, diff);
                min_diff         = fminf(min_diff, diff);
            }
            for (uint32_t j = loop_limit + 1U; j < nbins; ++j) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                              prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
                min_diff = fminf(min_diff, diff);
            }
            if ((box.flags & kBoxNeedPos) != 0U) {
                const float snr_pos =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                        __fmul_rn(box.b, total_sum)),
                              inv_stdnoise);
                acc.update(snr_pos, priors.x, wlse_tau);
            }
            const float snr_neg =
                __fmul_rn(__fsub_rn(__fmul_rn(box.b, total_sum),
                                    __fmul_rn(box.hb, min_diff)),
                          inv_stdnoise);
            acc.update(snr_neg, priors.y, wlse_tau);
        }
    }
    return acc.finish(wlse_tau, wlse_nwidths);
}

template <bool kSfuExp>
__device__ __forceinline__ float
wlse_boxcar_snr_from_prefix_warp(const float* __restrict__ s_prefix,
                                 uint32_t nbins,
                                 const BoxWidth* __restrict__ widths,
                                 const float2* __restrict__ wlse_priors,
                                 uint32_t nwidths,
                                 float inv_stdnoise,
                                 float wlse_tau,
                                 uint32_t wlse_nwidths,
                                 uint32_t lane) {
    const float total_sum = s_prefix[nbins - 1U];
    WlseDtsAccum<kSfuExp> acc;
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box        = widths[iw];
        const uint32_t w          = box.w;
        const uint32_t loop_limit = nbins - w;
        if ((box.flags & kBoxNeedNeg) == 0U) {
            float max_diff = ::cuda::std::numeric_limits<float>::lowest();
            if (lane == 0U) {
                max_diff = s_prefix[w - 1U];
            }
            for (uint32_t j = 1U + lane; j <= loop_limit; j += 32U) {
                max_diff = fmaxf(max_diff, __fsub_rn(s_prefix[j + w - 1U],
                                                     s_prefix[j - 1U]));
            }
            for (uint32_t j = loop_limit + 1U + lane; j < nbins; j += 32U) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, s_prefix[j - 1U]),
                              s_prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                max_diff = fmaxf(
                    max_diff, __shfl_xor_sync(0xFFFFFFFFU, max_diff, offset));
            }
            if (lane == 0U) {
                const float snr =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                        __fmul_rn(box.b, total_sum)),
                              inv_stdnoise);
                acc.update(snr, wlse_priors[iw].x, wlse_tau);
            }
        } else {
            float max_diff = ::cuda::std::numeric_limits<float>::lowest();
            float min_diff = ::cuda::std::numeric_limits<float>::max();
            if (lane == 0U) {
                const float w0 = s_prefix[w - 1U];
                max_diff       = w0;
                min_diff       = w0;
            }
            for (uint32_t j = 1U + lane; j <= loop_limit; j += 32U) {
                const float diff =
                    __fsub_rn(s_prefix[j + w - 1U], s_prefix[j - 1U]);
                max_diff = fmaxf(max_diff, diff);
                min_diff = fminf(min_diff, diff);
            }
            for (uint32_t j = loop_limit + 1U + lane; j < nbins; j += 32U) {
                const float diff =
                    __fadd_rn(__fsub_rn(total_sum, s_prefix[j - 1U]),
                              s_prefix[j + w - 1U - nbins]);
                max_diff = fmaxf(max_diff, diff);
                min_diff = fminf(min_diff, diff);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                max_diff = fmaxf(
                    max_diff, __shfl_xor_sync(0xFFFFFFFFU, max_diff, offset));
                min_diff = fminf(
                    min_diff, __shfl_xor_sync(0xFFFFFFFFU, min_diff, offset));
            }
            if (lane == 0U) {
                const float2 priors = wlse_priors[iw];
                if ((box.flags & kBoxNeedPos) != 0U) {
                    const float snr_pos =
                        __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                            __fmul_rn(box.b, total_sum)),
                                  inv_stdnoise);
                    acc.update(snr_pos, priors.x, wlse_tau);
                }
                const float snr_neg =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.b, total_sum),
                                        __fmul_rn(box.hb, min_diff)),
                              inv_stdnoise);
                acc.update(snr_neg, priors.y, wlse_tau);
            }
        }
    }
    const float result =
        (lane == 0U) ? acc.finish(wlse_tau, wlse_nwidths) : 0.0F;
    return __shfl_sync(0xFFFFFFFFU, result, 0);
}

// Register-resident scorer for NB in {32, 64, 128} and WMAX <= NB / 2.
template <uint32_t NB, uint32_t WMAX> struct RegScorer {
    static_assert(NB % 4 == 0 && WMAX <= NB / 2);
    static constexpr uint32_t kMaxBins = NB;
    static constexpr bool kHasWarpRun  = false;

    template <bool kStore>
    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        uint32_t stage,
        uint32_t branch,
        uint32_t global_trial,
        const TrialSimParams& p) {
        float prefix[NB];
        {
            TrialNoiseStream rng;
            rng.init_seq(p.seed, 2U, stage, branch, global_trial, p.normal_lut,
                         __fsqrt_rn(p.var_add), p.use_philox != 0U);
            const auto* in4   = reinterpret_cast<const float4*>(in_row);
            auto* out4        = reinterpret_cast<float4*>(out_row);
            const auto* prof4 = reinterpret_cast<const float4*>(p.profile);

#pragma unroll
            for (uint32_t j = 0; j < NB / 4; ++j) {
                const float4 data  = in4[j];
                const float4 prof  = prof4[j];
                const float4 noise = rng.next4();
                const float4 out =
                    make_float4(fmaf(prof.x, branch_scale, noise.x + data.x),
                                fmaf(prof.y, branch_scale, noise.y + data.y),
                                fmaf(prof.z, branch_scale, noise.z + data.z),
                                fmaf(prof.w, branch_scale, noise.w + data.w));
                if constexpr (kStore) {
                    out4[j] = out;
                }
                prefix[(4 * j) + 0] =
                    (j == 0) ? out.x : prefix[(4 * j) - 1] + out.x;
                prefix[(4 * j) + 1] = prefix[(4 * j) + 0] + out.y;
                prefix[(4 * j) + 2] = prefix[(4 * j) + 1] + out.z;
                prefix[(4 * j) + 3] = prefix[(4 * j) + 2] + out.w;
            }
        }

        const float total_sum    = prefix[NB - 1];
        const float inv_stdnoise = inv_stdnoise_of(p.var_in, p.var_add);
        float max_snr            = ::cuda::std::numeric_limits<float>::lowest();
        auto eval_width = [&]<uint32_t W>() __attribute__((always_inline)) {
            const BoxWidth box = p.box_by_len[W];
            if (box.w == 0) {
                return;
            }
            if ((box.flags & kBoxNeedNeg) == 0U) {
                float max_diff = prefix[W - 1];
#pragma unroll
                for (uint32_t j = 1; j <= NB - W; ++j) {
                    max_diff =
                        fmaxf(max_diff, prefix[j + W - 1] - prefix[j - 1]);
                }
#pragma unroll
                for (uint32_t j = NB - W + 1; j < NB; ++j) {
                    max_diff = fmaxf(max_diff, (total_sum - prefix[j - 1]) +
                                                   prefix[j + W - 1 - NB]);
                }
                const float snr =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                        __fmul_rn(box.b, total_sum)),
                              inv_stdnoise);
                max_snr = fmaxf(max_snr, snr);
            } else {
                const float w0 = prefix[W - 1];
                float max_diff = w0;
                float min_diff = w0;
#pragma unroll
                for (uint32_t j = 1; j <= NB - W; ++j) {
                    const float diff = prefix[j + W - 1] - prefix[j - 1];
                    max_diff         = fmaxf(max_diff, diff);
                    min_diff         = fminf(min_diff, diff);
                }
#pragma unroll
                for (uint32_t j = NB - W + 1; j < NB; ++j) {
                    const float diff =
                        (total_sum - prefix[j - 1]) + prefix[j + W - 1 - NB];
                    max_diff = fmaxf(max_diff, diff);
                    min_diff = fminf(min_diff, diff);
                }
                if ((box.flags & kBoxNeedPos) != 0U) {
                    const float snr_pos =
                        __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                            __fmul_rn(box.b, total_sum)),
                                  inv_stdnoise);
                    max_snr = fmaxf(max_snr, snr_pos);
                }
                const float snr_neg =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.b, total_sum),
                                        __fmul_rn(box.hb, min_diff)),
                              inv_stdnoise);
                max_snr = fmaxf(max_snr, snr_neg);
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

    template <bool kStore>
    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        uint32_t stage,
        uint32_t branch,
        uint32_t global_trial,
        const TrialSimParams& p) {
        TrialNoiseStream rng;
        rng.init_seq(p.seed, 2U, stage, branch, global_trial, p.normal_lut,
                     __fsqrt_rn(p.var_add), p.use_philox != 0U);
        const auto* in4   = reinterpret_cast<const float4*>(in_row);
        auto* out4        = reinterpret_cast<float4*>(out_row);
        const auto* prof4 = reinterpret_cast<const float4*>(p.profile);

        float prefix[MAX_BINS];
        float acc                = 0.0F;
        const uint32_t vec_count = p.nbins_padded / 4U;
#pragma unroll 4
        for (uint32_t j = 0; j < vec_count; ++j) {
            const float4 data  = in4[j];
            const float4 prof  = prof4[j];
            const float4 noise = rng.next4();
            const float4 out =
                make_float4(fmaf(prof.x, branch_scale, noise.x + data.x),
                            fmaf(prof.y, branch_scale, noise.y + data.y),
                            fmaf(prof.z, branch_scale, noise.z + data.z),
                            fmaf(prof.w, branch_scale, noise.w + data.w));
            if constexpr (kStore) {
                out4[j] = out;
            }
            acc                 = (j == 0U) ? out.x : acc + out.x;
            prefix[(4 * j) + 0] = acc;
            acc                 = acc + out.y;
            prefix[(4 * j) + 1] = acc;
            acc                 = acc + out.z;
            prefix[(4 * j) + 2] = acc;
            acc                 = acc + out.w;
            prefix[(4 * j) + 3] = acc;
        }
        const float inv_stdnoise = inv_stdnoise_of(p.var_in, p.var_add);
        if constexpr (kWlse) {
            return wlse_boxcar_snr_from_prefix<kSfuExp>(
                prefix, p.nbins, p.widths, p.wlse_priors, p.nwidths,
                inv_stdnoise, p.wlse_tau, p.wlse_nwidths);
        }
        return max_boxcar_snr_from_prefix(prefix, p.nbins, p.widths, p.nwidths,
                                          inv_stdnoise);
    }

    template <bool kStore>
    __device__ __forceinline__ static float
    run_warp(const float* __restrict__ in_row,
             float* __restrict__ out_row,
             float* __restrict__ s_prefix,
             float branch_scale,
             uint32_t stage,
             uint32_t branch,
             uint32_t global_trial,
             const TrialSimParams& p) {
        const uint32_t lane      = threadIdx.x & 31U;
        const float sd           = __fsqrt_rn(p.var_add);
        const auto* in4          = reinterpret_cast<const float4*>(in_row);
        auto* out4               = reinterpret_cast<float4*>(out_row);
        const auto* prof4        = reinterpret_cast<const float4*>(p.profile);
        auto* sp4                = reinterpret_cast<float4*>(s_prefix);
        const uint32_t vec_count = p.nbins_padded / 4U;
        for (uint32_t j = lane; j < vec_count; j += 32U) {
            const float4 noise = TrialNoiseStream::draw_vec4_at(
                p.seed, 2U, stage, branch, global_trial, j, p.normal_lut, sd,
                p.use_philox != 0U);
            const float4 data = in4[j];
            const float4 prof = prof4[j];
            const float4 out =
                make_float4(fmaf(prof.x, branch_scale, noise.x + data.x),
                            fmaf(prof.y, branch_scale, noise.y + data.y),
                            fmaf(prof.z, branch_scale, noise.z + data.z),
                            fmaf(prof.w, branch_scale, noise.w + data.w));
            if constexpr (kStore) {
                out4[j] = out;
            }
            sp4[j] = out;
        }
        __syncwarp();
        if (lane == 0U) {
            float acc = 0.0F;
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

        const float inv_stdnoise = inv_stdnoise_of(p.var_in, p.var_add);
        if constexpr (kWlse) {
            return wlse_boxcar_snr_from_prefix_warp<kSfuExp>(
                s_prefix, p.nbins, p.widths, p.wlse_priors, p.nwidths,
                inv_stdnoise, p.wlse_tau, p.wlse_nwidths, lane);
        }

        const float total_sum = s_prefix[p.nbins - 1U];
        float max_snr         = ::cuda::std::numeric_limits<float>::lowest();
        for (uint32_t iw = 0U; iw < p.nwidths; ++iw) {
            const BoxWidth box        = p.widths[iw];
            const uint32_t w          = box.w;
            const uint32_t loop_limit = p.nbins - w;
            if ((box.flags & kBoxNeedNeg) == 0U) {
                float max_diff = ::cuda::std::numeric_limits<float>::lowest();
                if (lane == 0U) {
                    max_diff = s_prefix[w - 1U];
                }
                for (uint32_t j = 1U + lane; j <= loop_limit; j += 32U) {
                    max_diff = fmaxf(max_diff, __fsub_rn(s_prefix[j + w - 1U],
                                                         s_prefix[j - 1U]));
                }
                for (uint32_t j = loop_limit + 1U + lane; j < p.nbins;
                     j += 32U) {
                    const float diff =
                        __fadd_rn(__fsub_rn(total_sum, s_prefix[j - 1U]),
                                  s_prefix[j + w - 1U - p.nbins]);
                    max_diff = fmaxf(max_diff, diff);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    max_diff = fmaxf(
                        max_diff,
                        __shfl_xor_sync(0xFFFFFFFFU, max_diff, offset));
                }
                const float snr =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                        __fmul_rn(box.b, total_sum)),
                              inv_stdnoise);
                max_snr = fmaxf(max_snr, snr);
            } else {
                float max_diff = ::cuda::std::numeric_limits<float>::lowest();
                float min_diff = ::cuda::std::numeric_limits<float>::max();
                if (lane == 0U) {
                    const float w0 = s_prefix[w - 1U];
                    max_diff       = w0;
                    min_diff       = w0;
                }
                for (uint32_t j = 1U + lane; j <= loop_limit; j += 32U) {
                    const float diff =
                        __fsub_rn(s_prefix[j + w - 1U], s_prefix[j - 1U]);
                    max_diff = fmaxf(max_diff, diff);
                    min_diff = fminf(min_diff, diff);
                }
                for (uint32_t j = loop_limit + 1U + lane; j < p.nbins;
                     j += 32U) {
                    const float diff =
                        __fadd_rn(__fsub_rn(total_sum, s_prefix[j - 1U]),
                                  s_prefix[j + w - 1U - p.nbins]);
                    max_diff = fmaxf(max_diff, diff);
                    min_diff = fminf(min_diff, diff);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    max_diff = fmaxf(
                        max_diff,
                        __shfl_xor_sync(0xFFFFFFFFU, max_diff, offset));
                    min_diff = fminf(
                        min_diff,
                        __shfl_xor_sync(0xFFFFFFFFU, min_diff, offset));
                }
                if ((box.flags & kBoxNeedPos) != 0U) {
                    const float snr_pos =
                        __fmul_rn(__fsub_rn(__fmul_rn(box.hb, max_diff),
                                            __fmul_rn(box.b, total_sum)),
                                  inv_stdnoise);
                    max_snr = fmaxf(max_snr, snr_pos);
                }
                const float snr_neg =
                    __fmul_rn(__fsub_rn(__fmul_rn(box.b, total_sum),
                                        __fmul_rn(box.hb, min_diff)),
                              inv_stdnoise);
                max_snr = fmaxf(max_snr, snr_neg);
            }
        }
        return max_snr;
    }
};

// Dispatch to the fastest reachable scorer (prunes unreachable <32,32> & <64,64>).
template <typename F>
void dispatch_scorer(SizeType nbins,
                     SizeType nbins_padded,
                     SizeType wmax,
                     bool use_wlse,
                     bool wlse_sfu_exp,
                     F&& f) {
    if (use_wlse) {
        auto dispatch_wlse = [&]<bool kSfu>() {
            if (nbins_padded <= 32) {
                return f.template operator()<GenericScorer<32, true, kSfu>>();
            }
            if (nbins_padded <= 64) {
                return f.template operator()<GenericScorer<64, true, kSfu>>();
            }
            if (nbins_padded <= 128) {
                return f.template operator()<GenericScorer<128, true, kSfu>>();
            }
            if (nbins_padded <= 256) {
                return f.template operator()<GenericScorer<256, true, kSfu>>();
            }
            if (nbins_padded <= 512) {
                return f.template operator()<GenericScorer<512, true, kSfu>>();
            }
            if (nbins_padded <= 1024) {
                return f.template operator()<GenericScorer<1024, true, kSfu>>();
            }
            throw std::runtime_error("dts::cuda: nbins exceeds 1024");
        };
        if (wlse_sfu_exp) {
            return dispatch_wlse.template operator()<true>();
        }
        return dispatch_wlse.template operator()<false>();
    }

    // Canonical widths satisfy wmax <= nbins / 2, so only 6 RegScorer
    // specializations are reachable: <32,16>, <64,16/32>, <128,16/32/64>.
    auto by_wmax = [&]<uint32_t NB>() {
        if (wmax <= 16) {
            return f.template operator()<RegScorer<NB, 16>>();
        }
        if constexpr (NB >= 64) {
            if (wmax <= 32) {
                return f.template operator()<RegScorer<NB, 32>>();
            }
        }
        if constexpr (NB >= 128) {
            return f.template operator()<RegScorer<NB, 64>>();
        }
    };
    if (nbins == nbins_padded && wmax <= nbins / 2) {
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
    if (nbins_padded <= 32) {
        return f.template operator()<GenericScorer<32>>();
    }
    if (nbins_padded <= 64) {
        return f.template operator()<GenericScorer<64>>();
    }
    if (nbins_padded <= 128) {
        return f.template operator()<GenericScorer<128>>();
    }
    if (nbins_padded <= 256) {
        return f.template operator()<GenericScorer<256>>();
    }
    if (nbins_padded <= 512) {
        return f.template operator()<GenericScorer<512>>();
    }
    if (nbins_padded <= 1024) {
        return f.template operator()<GenericScorer<1024>>();
    }
    throw std::runtime_error("dts::cuda: nbins exceeds 1024");
}

template <typename Scorer>
__global__ void evaluate_stage_kernel(const float* __restrict__ in_folds,
                                      const uint32_t* __restrict__ n_in,
                                      float* __restrict__ out_folds,
                                      float* __restrict__ scores,
                                      TrialSimParams p,
                                      uint32_t ntrials,
                                      uint32_t stage,
                                      uint32_t tid_offset,
                                      uint32_t trial_offset,
                                      uint32_t tid_limit,
                                      uint32_t row_offset) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x + tid_offset;
    if (tid >= tid_limit) {
        return;
    }
    const uint32_t branch   = tid / ntrials;
    const uint32_t trial_id = tid % ntrials;
    const uint32_t nsurv    = n_in[branch];
    const uint64_t out_row =
        (static_cast<uint64_t>(branch) * ntrials) + trial_id - row_offset;
    if (nsurv == 0U) {
        scores[out_row] = -FLT_MAX;
        return;
    }
    uint32_t src = trial_id;
    if (trial_id >= nsurv) {
        const float u =
            eval_uniform_dev(p.seed, 3U, stage, 0U, branch,
                             trial_id + trial_offset, p.use_philox != 0U);
        src = survivor_slot(u, nsurv);
    }
    const uint64_t src_row =
        (static_cast<uint64_t>(branch) * ntrials) + src - row_offset;
    scores[out_row] = Scorer::template run<true>(
        in_folds + (src_row * p.nbins_padded),
        out_folds + (out_row * p.nbins_padded),
        (branch == 1U) ? p.bias_snr : 0.0F, stage, branch,
        trial_id + trial_offset, p);
}

template <typename Scorer, uint32_t kBlock = 256>
__global__ __launch_bounds__(kBlock, 1) void evaluate_stage_warp_kernel(
    const float* __restrict__ in_folds,
    const uint32_t* __restrict__ n_in,
    float* __restrict__ out_folds,
    float* __restrict__ scores,
    TrialSimParams p,
    uint32_t ntrials,
    uint32_t stage,
    uint32_t tid_offset,
    uint32_t trial_offset,
    uint32_t tid_limit,
    uint32_t row_offset) {
    static constexpr uint32_t kWarps = kBlock / 32U;
    __shared__ alignas(16) float s_prefix[kWarps * Scorer::kMaxBins];
    const uint32_t warp_in_block = threadIdx.x / 32U;
    const uint32_t lane          = threadIdx.x & 31U;
    const uint64_t tid64 = (static_cast<uint64_t>(blockIdx.x) * kWarps) +
                           warp_in_block + tid_offset;
    if (tid64 >= tid_limit) {
        return;
    }
    const auto tid          = static_cast<uint32_t>(tid64);
    const uint32_t branch   = tid / ntrials;
    const uint32_t trial_id = tid % ntrials;
    const uint32_t nsurv    = n_in[branch];
    const uint64_t out_row =
        (static_cast<uint64_t>(branch) * ntrials) + trial_id - row_offset;
    if (nsurv == 0U) {
        if (lane == 0U) {
            scores[out_row] = -FLT_MAX;
        }
        return;
    }
    uint32_t src = trial_id;
    if (lane == 0U && trial_id >= nsurv) {
        const float u =
            eval_uniform_dev(p.seed, 3U, stage, 0U, branch,
                             trial_id + trial_offset, p.use_philox != 0U);
        src = survivor_slot(u, nsurv);
    }
    src = __shfl_sync(0xFFFFFFFFU, src, 0);
    const uint64_t src_row =
        (static_cast<uint64_t>(branch) * ntrials) + src - row_offset;
    const float score = Scorer::template run_warp<true>(
        in_folds + (src_row * p.nbins_padded),
        out_folds + (out_row * p.nbins_padded),
        s_prefix + (warp_in_block * Scorer::kMaxBins),
        (branch == 1U) ? p.bias_snr : 0.0F, stage, branch,
        trial_id + trial_offset, p);
    if (lane == 0U) {
        scores[out_row] = score;
    }
}

template <typename Scorer>
__global__ void h1_pruned_stage_kernel(const float* __restrict__ in_folds,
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
    const uint32_t k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n_active) {
        return;
    }
    const uint32_t trial_id = active_trial[k];
    const float prev_m      = margins[trial_offset + trial_id];
    if (prev_m <= min_margin) {
        keep[k] = 0U;
        return;
    }
    const uint32_t slot_in = active_slot != nullptr ? active_slot[k] : k;
    const float score      = Scorer::template run<true>(
        in_folds + (static_cast<uint64_t>(slot_in) * p.nbins_padded),
        out_folds + (static_cast<uint64_t>(k) * p.nbins_padded), p.bias_snr,
        stage, 1U, trial_id + trial_offset, p);
    const float m                    = fminf(prev_m, score - threshold);
    margins[trial_offset + trial_id] = m;
    keep[k] = (m > min_margin) ? uint8_t{1} : uint8_t{0};
}

template <typename Scorer, uint32_t kBlock = 256>
__global__ __launch_bounds__(kBlock, 1) void h1_pruned_stage_warp_kernel(
    const float* __restrict__ in_folds,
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
    static constexpr uint32_t kWarps = kBlock / 32U;
    __shared__ alignas(16) float s_prefix[kWarps * Scorer::kMaxBins];
    const uint32_t warp_in_block = threadIdx.x / 32U;
    const uint32_t lane          = threadIdx.x & 31U;
    const uint64_t k64 =
        (static_cast<uint64_t>(blockIdx.x) * kWarps) + warp_in_block;
    if (k64 >= n_active) {
        return;
    }
    const auto k            = static_cast<uint32_t>(k64);
    const uint32_t trial_id = active_trial[k];
    float prev_m            = 0.0F;
    if (lane == 0U) {
        prev_m = margins[trial_offset + trial_id];
    }
    prev_m = __shfl_sync(0xFFFFFFFFU, prev_m, 0);
    if (prev_m <= min_margin) {
        if (lane == 0U) {
            keep[k] = 0U;
        }
        return;
    }
    const uint32_t slot_in = active_slot != nullptr ? active_slot[k] : k;
    const float score      = Scorer::template run_warp<true>(
        in_folds + (static_cast<uint64_t>(slot_in) * p.nbins_padded),
        out_folds + (static_cast<uint64_t>(k) * p.nbins_padded),
        s_prefix + (warp_in_block * Scorer::kMaxBins), p.bias_snr, stage, 1U,
        trial_id + trial_offset, p);
    if (lane == 0U) {
        const float m                    = fminf(prev_m, score - threshold);
        margins[trial_offset + trial_id] = m;
        keep[k] = (m > min_margin) ? uint8_t{1} : uint8_t{0};
    }
}

template <typename Scorer> struct ScorerLaunch {
    static void evaluate_stage(dim3 grid,
                               dim3 block,
                               cudaStream_t stream,
                               const float* in_folds,
                               const uint32_t* n_in,
                               float* out_folds,
                               float* scores,
                               TrialSimParams p,
                               uint32_t ntrials,
                               uint32_t stage,
                               uint32_t tid_offset,
                               uint32_t trial_offset,
                               uint32_t tid_limit,
                               uint32_t row_offset = 0U);

    static void h1_pruned_stage(cudaStream_t stream,
                                const float* in_folds,
                                float* out_folds,
                                const uint32_t* active_slot,
                                const uint32_t* active_trial,
                                float* margins,
                                uint8_t* keep,
                                TrialSimParams p,
                                uint32_t n_active,
                                uint32_t stage,
                                uint32_t trial_offset,
                                float threshold,
                                float min_margin);
};

template <typename Scorer>
void ScorerLaunch<Scorer>::evaluate_stage(dim3 grid,
                                          dim3 block,
                                          cudaStream_t stream,
                                          const float* in_folds,
                                          const uint32_t* n_in,
                                          float* out_folds,
                                          float* scores,
                                          TrialSimParams p,
                                          uint32_t ntrials,
                                          uint32_t stage,
                                          uint32_t tid_offset,
                                          uint32_t trial_offset,
                                          uint32_t tid_limit,
                                          uint32_t row_offset) {
    if constexpr (Scorer::kHasWarpRun) {
        (void)grid;
        (void)block;
        constexpr uint32_t kBlock = 256;
        constexpr uint32_t kWarps = kBlock / 32U;
        const uint32_t n_active =
            tid_limit > tid_offset ? (tid_limit - tid_offset) : 0U;
        if (n_active == 0U) {
            return;
        }
        const dim3 warp_grid((n_active + kWarps - 1U) / kWarps);
        evaluate_stage_warp_kernel<Scorer, kBlock>
            <<<warp_grid, kBlock, 0, stream>>>(
                in_folds, n_in, out_folds, scores, p, ntrials, stage,
                tid_offset, trial_offset, tid_limit, row_offset);
    } else {
        evaluate_stage_kernel<Scorer><<<grid, block, 0, stream>>>(
            in_folds, n_in, out_folds, scores, p, ntrials, stage, tid_offset,
            trial_offset, tid_limit, row_offset);
    }
}

template <typename Scorer>
void ScorerLaunch<Scorer>::h1_pruned_stage(cudaStream_t stream,
                                           const float* in_folds,
                                           float* out_folds,
                                           const uint32_t* active_slot,
                                           const uint32_t* active_trial,
                                           float* margins,
                                           uint8_t* keep,
                                           TrialSimParams p,
                                           uint32_t n_active,
                                           uint32_t stage,
                                           uint32_t trial_offset,
                                           float threshold,
                                           float min_margin) {
    if (n_active == 0U) {
        return;
    }
    constexpr uint32_t kBlock = 256;
    if constexpr (Scorer::kHasWarpRun) {
        constexpr uint32_t kWarps = kBlock / 32U;
        const dim3 grid((n_active + kWarps - 1U) / kWarps);
        h1_pruned_stage_warp_kernel<Scorer, kBlock>
            <<<grid, kBlock, 0, stream>>>(
                in_folds, out_folds, active_slot, active_trial, margins, keep,
                p, n_active, stage, trial_offset, threshold, min_margin);
    } else {
        const dim3 grid((n_active + kBlock - 1U) / kBlock);
        h1_pruned_stage_kernel<Scorer><<<grid, kBlock, 0, stream>>>(
            in_folds, out_folds, active_slot, active_trial, margins, keep, p,
            n_active, stage, trial_offset, threshold, min_margin);
    }
}

extern template struct ScorerLaunch<RegScorer<32, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 16>>;
extern template struct ScorerLaunch<RegScorer<128, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 64>>;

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
