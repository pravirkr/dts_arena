#pragma once

/**
 * @file keyed_rng.hpp
 * @brief Exact DTS_HD keyed PCG32 streams, domain-separated seed derivation,
 * and sign-bit + half-normal LUT + exact IEEE-rounded AS241 tail normal draw.
 *
 * Guarantees:
 * - 1 uint32_t word per N(mean, stddev^2) draw.
 * - No +4.3255 sigma right-tail truncation (symmetric out to 6.34 sigma).
 * - Exact CPU == CUDA bit-parity (explicit IEEE _rn intrinsics on device).
 * - Zero Boost dependency: LUT initialized via erfc + Newton-Raphson to
 *   double-precision machine epsilon (< 2e-16).
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numbers>
#include <span>
#include <vector>

#include "dts/types.hpp"

namespace dts::rng {

class PCG32 {
public:
    using ResultType = uint32_t;
    using StateType  = uint64_t;

    static constexpr StateType kDefaultState  = 0x853c49e6748fea9bULL;
    static constexpr StateType kDefaultStream = 0xda3e39cb94b95bdbULL;
    static constexpr StateType kMult          = 0x5851f42d4c957f2dULL;

    DTS_HD PCG32() { seed_seq(kDefaultState, kDefaultStream); }
    DTS_HD explicit PCG32(StateType seed, StateType stream = kDefaultStream) {
        seed_seq(seed, stream);
    }

    DTS_HD void seed_seq(StateType seed, StateType stream) {
        m_state = 0U;
        m_inc   = (stream << 1U) | 1U;
        operator()();
        m_state += seed;
        operator()();
    }

    DTS_HD ResultType operator()() noexcept {
        const StateType oldstate = m_state;
        m_state                  = (oldstate * kMult) + m_inc;
        const auto xorshifted =
            static_cast<ResultType>(((oldstate >> 18U) ^ oldstate) >> 27U);
        const auto rot = static_cast<ResultType>(oldstate >> 59U);
        return (xorshifted >> rot) | (xorshifted << ((~rot + 1U) & 31U));
    }

    /// Exact O(log delta) jump-ahead in the PCG32 LCG stream (lets warp lanes
    /// draw bit-identical words to sequential CPU generation).
    DTS_HD void advance(uint64_t delta) noexcept {
        StateType cur_mult = kMult;
        StateType cur_plus = m_inc;
        StateType acc_mult = 1U;
        StateType acc_plus = 0U;
        while (delta > 0U) {
            if ((delta & 1U) != 0U) {
                acc_mult *= cur_mult;
                acc_plus = (acc_plus * cur_mult) + cur_plus;
            }
            cur_plus = (cur_mult + 1U) * cur_plus;
            cur_mult *= cur_mult;
            delta >>= 1U;
        }
        m_state = (acc_mult * m_state) + acc_plus;
    }

    /// advance(kDelta) for a compile-time distance: one multiply-add.
    template <uint64_t kDelta> DTS_HD void jump() noexcept {
        constexpr Jump kJump = make_jump(kDelta);
        m_state              = (kJump.mult * m_state) + (kJump.plus * m_inc);
    }

    /// LCG state x and increment c: x <- kMult x + c per word.
    [[nodiscard]] DTS_HD StateType state() const noexcept { return m_state; }
    [[nodiscard]] DTS_HD StateType increment() const noexcept { return m_inc; }
    DTS_HD void set_state(StateType state) noexcept { m_state = state; }

    DTS_HD static constexpr ResultType min() noexcept {
        return ResultType{0};
    }
    DTS_HD static constexpr ResultType max() noexcept {
        return ~ResultType{0};
    }

private:
    /// n steps of the LCG: x <- mult x + plus c.
    struct Jump {
        StateType mult{1U};
        StateType plus{0U};
    };
    DTS_HD static constexpr Jump make_jump(uint64_t n) noexcept {
        Jump out;
        Jump cur{kMult, 1U};
        for (; n > 0U; n >>= 1U) {
            if ((n & 1U) != 0U) {
                out.mult *= cur.mult;
                out.plus = (out.plus * cur.mult) + cur.plus;
            }
            cur.plus = (cur.mult + 1U) * cur.plus;
            cur.mult *= cur.mult;
        }
        return out;
    }

    StateType m_state{};
    StateType m_inc{};
};

/// SplitMix64 finaliser.
[[nodiscard]] DTS_HD constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

/// Domain-separated seed derivation: hashing seed before mixing salt eliminates
/// XOR role collisions across nearby seeds/salts.
[[nodiscard]] DTS_HD constexpr uint64_t derive_seed(uint64_t seed,
                                                    uint64_t salt) noexcept {
    return splitmix64(splitmix64(seed) ^ salt);
}

/// Keyed PCG32 stream independent of thread count or scheduling.
[[nodiscard]] DTS_HD inline PCG32 make_keyed_pcg32(uint64_t seed,
                                                   uint32_t purpose,
                                                   uint32_t stage,
                                                   uint32_t parent,
                                                   uint32_t branch,
                                                   uint32_t trial) noexcept {
    uint64_t mixed = splitmix64(seed ^ (static_cast<uint64_t>(purpose) << 48U));
    mixed          = splitmix64(mixed ^ (static_cast<uint64_t>(stage) << 32U));
    mixed          = splitmix64(mixed ^ parent);
    mixed =
        splitmix64(mixed ^ ((static_cast<uint64_t>(branch) << 40U) ^ trial));
    return PCG32(mixed, splitmix64(mixed ^ 0xda3e39cb94b95bdbULL));
}

/// Uniform float in [0, 1) with 24 exact mantissa bits.
[[nodiscard]] DTS_HD inline float unit_interval(PCG32& rng) noexcept {
    return static_cast<float>(rng() >> 8U) * 0x1p-24F;
}

/// Lemire bounded uniform index in [0, max_value].
[[nodiscard]] DTS_HD inline SizeType
uniform_index(PCG32& rng, SizeType max_value) noexcept {
    const uint64_t range = static_cast<uint64_t>(max_value) + 1ULL;
    uint64_t x           = rng();
    uint64_t m           = x * range;
    auto l               = static_cast<uint32_t>(m);
    if (l < range) {
        const uint64_t t = (1ULL << 32U) % range;
        while (l < t) {
            x = rng();
            m = x * range;
            l = static_cast<uint32_t>(m);
        }
    }
    return static_cast<SizeType>(m >> 32U);
}

inline constexpr uint32_t kNormalCellBits  = 17U;
inline constexpr uint32_t kNormalFracBits  = 31U - kNormalCellBits;
inline constexpr SizeType kNormalLutSize   = (SizeType{1} << kNormalCellBits) + 1;
inline constexpr uint32_t kNormalTailCells = 4U;

[[nodiscard]] DTS_HD inline double
fused_mul_add(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

[[nodiscard]] DTS_HD inline double rounded_div(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

[[nodiscard]] DTS_HD inline double rounded_sqrt(double a) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

/// Exact bit-identical CPU/CUDA far-tail quantile: z with P(X > z) = (2q+1)2^-33
/// for outermost cells (z in 4.17..6.34), AS 241 PPND7 rational form.
[[nodiscard]] DTS_HD inline float normal_tail_quantile(uint32_t q) noexcept {
    constexpr double kLn2 = 0.693147180559945309417;
    auto f                = static_cast<double>((2U * q) + 1U);
    int e                 = 0;
    while (f >= 1.4142135623730951) {
        f *= 0.5;
        ++e;
    }
    const double t  = rounded_div(f - 1.0, f + 1.0);
    const double t2 = fused_mul_add(t, t, 0.0);
    double series   = 1.0 / 13.0;
    series          = fused_mul_add(series, t2, 1.0 / 11.0);
    series          = fused_mul_add(series, t2, 1.0 / 9.0);
    series          = fused_mul_add(series, t2, 1.0 / 7.0);
    series          = fused_mul_add(series, t2, 1.0 / 5.0);
    series          = fused_mul_add(series, t2, 1.0 / 3.0);
    series          = fused_mul_add(series, t2, 1.0);
    const double e_ln2 = fused_mul_add(static_cast<double>(33 - e), kLn2, 0.0);
    const double r = rounded_sqrt(fused_mul_add(-2.0 * t, series, e_ln2)) - 1.6;
    double num     = 1.7023821103e-1;
    num            = fused_mul_add(num, r, 1.3067284816);
    num            = fused_mul_add(num, r, 2.7568153900);
    num            = fused_mul_add(num, r, 1.4234372777);
    double den     = 1.2021132975e-1;
    den            = fused_mul_add(den, r, 7.3700164250e-1);
    den            = fused_mul_add(den, r, 1.0);
    return static_cast<float>(rounded_div(num, den));
}

/// One N(mean, stddev^2) draw from uniform word r and half-normal LUT.
[[nodiscard]] DTS_HD inline float normal_from_lut(uint32_t r,
                                                  const float* lut,
                                                  float mean,
                                                  float stddev) noexcept {
    constexpr uint32_t kSignBit  = 1U << 31U;
    constexpr uint32_t kFracMask = (1U << kNormalFracBits) - 1U;
    constexpr float kFracScale =
        1.0F / static_cast<float>(2U << kNormalFracBits);
    const bool positive = (r & kSignBit) != 0U;
    const uint32_t q    = positive ? ~r : r;
    const uint32_t cell = q >> kNormalFracBits;
    float z             = 0.0F;
    if (cell < kNormalTailCells) {
        z = normal_tail_quantile(q);
    } else {
        const float frac =
            static_cast<float>((2U * (q & kFracMask)) + 1U) * kFracScale;
#if defined(__CUDA_ARCH__)
        z = __fmaf_rn(frac, __fsub_rn(lut[cell + 1], lut[cell]), lut[cell]);
#else
        z = std::fma(frac, lut[cell + 1] - lut[cell], lut[cell]);
#endif
    }
    z = positive ? z : -z;
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(z, stddev, mean);
#else
    return std::fma(z, stddev, mean);
#endif
}

/// Exact upper-tail normal quantile Phi^{-1}(1 - p) for p in (0, 0.5]
/// via erfc + Halley/Newton refinement (double-precision machine accuracy).
inline double upper_normal_quantile_f64(double p) noexcept {
    if (p >= 0.5) {
        return 0.0;
    }
    constexpr double kInvSqrt2   = 0.70710678118654752440084436210485;
    constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
    // Initial guess: Abramowitz & Stegun 26.2.23 (< 4.5e-4 abs error)
    const double t = std::sqrt(-2.0 * std::log(p));
    double z =
        t - ((2.515517 + (0.802853 * t) + (0.010328 * t * t)) /
             (1.0 + (1.432788 * t) + (0.189269 * t * t) + (0.001308 * t * t * t)));
    // 3 Halley steps drive error below 1e-15 across all p in [2^-18, 0.5].
    for (int it = 0; it < 3; ++it) {
        const double f   = (0.5 * std::erfc(z * kInvSqrt2)) - p;
        const double pdf = kInvSqrt2Pi * std::exp(-0.5 * z * z);
        const double u   = f / (-pdf);
        z -= u / (1.0 + (0.5 * z * u));
    }
    return z;
}

class NormalSampler {
public:
    /// One word per draw. Uses AVX-512 or AVX2 when compiled for it, with
    /// the same bits as the scalar loop (src/core/normal_sampler.cpp).
    static void generate(PCG32& rng,
                         std::span<float> out,
                         float mean,
                         float stddev) noexcept;

    [[nodiscard]] static std::span<const float> lut() {
        std::call_once(s_lut_init_flag, &NormalSampler::init_lut);
        return s_lut;
    }

private:
    static inline std::vector<float> s_lut;
    static inline std::once_flag s_lut_init_flag;

    static void init_lut() {
        s_lut.resize(kNormalLutSize);
        const double denom = static_cast<double>(2 * (kNormalLutSize - 1));
        for (SizeType i = 1; i < kNormalLutSize; ++i) {
            const double p = static_cast<double>(i) / denom;
            s_lut[i]       = static_cast<float>(upper_normal_quantile_f64(p));
        }
        s_lut[0] = s_lut[1];
    }
};

} // namespace dts::rng
