#pragma once

/**
 * @file device_rng.cuh
 * @brief Device RNG abstraction supporting:
 *   1. kKeyedLut (default): DTS_HD PCG32 + half-normal LUT + AS241 tail
 *      (exact CPU == CUDA bit-parity, including warp-coalesced jump-ahead).
 *   2. kPhilox (opt-in): stock cuRAND Philox4_32_10 for GPU timing parity
 *      against loki 82d1ab5 (zero MathDX/cuRANDDx dependency).
 */

#include <cstdint>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include "dts/keyed_rng.hpp"

namespace dts::cuda {

__device__ __forceinline__ uint64_t eval_subseq(uint32_t purpose,
                                                uint32_t stage,
                                                uint32_t parent,
                                                uint32_t branch,
                                                uint32_t trial) {
    return (static_cast<uint64_t>(purpose & 7U) << 61U) |
           (static_cast<uint64_t>(parent & 0xFFFFFFU) << 37U) |
           (static_cast<uint64_t>(stage & 0xFFFFU) << 21U) |
           (static_cast<uint64_t>(branch & 1U) << 20U) |
           static_cast<uint64_t>(trial & 0xFFFFFU);
}

__device__ __forceinline__ uint32_t survivor_slot(float u, uint32_t nsurv) {
    if (nsurv == 0U) {
        return 0U;
    }
    return min(static_cast<uint32_t>(__fmul_rn(u, static_cast<float>(nsurv))),
               nsurv - 1U);
}

__device__ __forceinline__ float eval_uniform_dev(uint64_t seed,
                                                  uint32_t purpose,
                                                  uint32_t stage,
                                                  uint32_t parent,
                                                  uint32_t branch,
                                                  uint32_t trial,
                                                  bool use_philox) {
    if (!use_philox) {
        auto gen =
            rng::make_keyed_pcg32(seed, purpose, stage, parent, branch, trial);
        return rng::unit_interval(gen);
    }
    curandStatePhilox4_32_10_t st;
    curand_init(seed, eval_subseq(purpose, stage, parent, branch, trial), 0ULL,
                &st);
    const float u = curand_uniform4(&st).x;
    return (u >= 1.0F) ? 0.0F : u;
}

/// Draw 4 N(0, stddev^2) values at 4-bin chunk index `vec4_idx` for a trial.
/// When use_philox == false, uses PCG32::advance(4 * vec4_idx) so warp-coalesced
/// and thread-sequential paths produce bit-identical floats to CPU.
struct TrialNoiseStream {
    bool use_philox{false};
    const float* lut{nullptr};
    float stddev{1.0F};
    rng::PCG32 pcg;
    curandStatePhilox4_32_10_t philox;

    __device__ __forceinline__ void init_seq(uint64_t seed,
                                             uint32_t purpose,
                                             uint32_t stage,
                                             uint32_t branch,
                                             uint32_t trial,
                                             const float* normal_lut,
                                             float sd,
                                             bool philox_mode) {
        use_philox = philox_mode;
        lut        = normal_lut;
        stddev     = sd;
        if (!use_philox) {
            pcg = rng::make_keyed_pcg32(seed, purpose, stage, 0U, branch, trial);
        } else {
            curand_init(seed, eval_subseq(purpose, stage, 0U, branch, trial),
                        0ULL, &philox);
        }
    }

    __device__ __forceinline__ float4 next4() {
        if (!use_philox) {
            const float x = rng::normal_from_lut(pcg(), lut, 0.0F, stddev);
            const float y = rng::normal_from_lut(pcg(), lut, 0.0F, stddev);
            const float z = rng::normal_from_lut(pcg(), lut, 0.0F, stddev);
            const float w = rng::normal_from_lut(pcg(), lut, 0.0F, stddev);
            return make_float4(x, y, z, w);
        }
        const float4 r = curand_normal4(&philox);
        return make_float4(__fmul_rn(r.x, stddev), __fmul_rn(r.y, stddev),
                           __fmul_rn(r.z, stddev), __fmul_rn(r.w, stddev));
    }

    __device__ __forceinline__ static float4
    draw_vec4_at(uint64_t seed,
                 uint32_t purpose,
                 uint32_t stage,
                 uint32_t branch,
                 uint32_t trial,
                 uint32_t vec4_idx,
                 const float* normal_lut,
                 float sd,
                 bool philox_mode) {
        if (!philox_mode) {
            auto gen =
                rng::make_keyed_pcg32(seed, purpose, stage, 0U, branch, trial);
            if (vec4_idx > 0U) {
                gen.advance(4ULL * vec4_idx);
            }
            return make_float4(
                rng::normal_from_lut(gen(), normal_lut, 0.0F, sd),
                rng::normal_from_lut(gen(), normal_lut, 0.0F, sd),
                rng::normal_from_lut(gen(), normal_lut, 0.0F, sd),
                rng::normal_from_lut(gen(), normal_lut, 0.0F, sd));
        }
        curandStatePhilox4_32_10_t st;
        curand_init(seed, eval_subseq(purpose, stage, 0U, branch, trial),
                    4ULL * vec4_idx, &st);
        const float4 r = curand_normal4(&st);
        return make_float4(__fmul_rn(r.x, sd), __fmul_rn(r.y, sd),
                           __fmul_rn(r.z, sd), __fmul_rn(r.w, sd));
    }
};

} // namespace dts::cuda
