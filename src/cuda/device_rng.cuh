#pragma once

/**
 * @file device_rng.cuh
 * @brief Device RNG abstraction supporting:
 *   1. kKeyedLut (default): DTS_HD PCG32 + half-normal LUT + AS241 tail
 *      (exact CPU == CUDA bit-parity, including warp-coalesced jump-ahead).
 *   2. kPhilox (opt-in): stock cuRAND Philox4_32_10, the generator family of
 *      loki's GPU engine, for timing comparisons.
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

/// N(0, stddev^2) draws of one trial, four bins at a time. One thread reads
/// the stream in order; the lanes of a warp can share it instead, lane l
/// drawing the groups l, l + 32, ... with the same values.
struct TrialNoiseStream {
    bool use_philox{false};
    const float* lut{nullptr};
    float stddev{1.0F};
    rng::PCG32 pcg;
    curandStatePhilox4_32_10_t philox;

    __device__ __forceinline__ TrialNoiseStream(uint64_t seed,
                                                uint32_t purpose,
                                                uint32_t stage,
                                                uint32_t branch,
                                                uint32_t trial,
                                                const float* normal_lut,
                                                float sd,
                                                bool philox_mode,
                                                uint32_t lane = 0U)
        : use_philox(philox_mode),
          lut(normal_lut),
          stddev(sd),
          pcg(0U, 0U) {
        if (use_philox) {
            curand_init(seed, eval_subseq(purpose, stage, 0U, branch, trial),
                        4ULL * lane, &philox);
        } else {
            pcg =
                rng::make_keyed_pcg32(seed, purpose, stage, 0U, branch, trial);
            if (lane != 0U) {
                pcg.advance(4ULL * lane);
            }
        }
    }

    /// After next4(): from this lane's group to its next one, 32 further on.
    __device__ __forceinline__ void skip_other_lanes() {
        if (use_philox) {
            skipahead(4ULL * 31ULL, &philox);
        } else {
            pcg.jump<4ULL * 31ULL>();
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
};

} // namespace dts::cuda
