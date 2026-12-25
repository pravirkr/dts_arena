#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <span>
#include <vector>

#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/scorer.hpp"

using Catch::Approx;

TEST_CASE("PCG32 advance matches sequential draws bit-for-bit", "[rng]") {
    dts::rng::PCG32 seq = dts::rng::make_keyed_pcg32(7139ULL, 2U, 5U, 0U, 1U, 42U);
    dts::rng::PCG32 jmp = dts::rng::make_keyed_pcg32(7139ULL, 2U, 5U, 0U, 1U, 42U);

    jmp.advance(64U);
    for (int i = 0; i < 64; ++i) {
        (void)seq();
    }
    for (int i = 0; i < 128; ++i) {
        REQUIRE(seq() == jmp());
    }
}

TEST_CASE("Half-normal LUT + AS241 tail is antisymmetric and accurate to 5.5 sigma",
          "[rng]") {
    const auto lut = dts::rng::NormalSampler::lut();
    REQUIRE(lut.size() == dts::rng::kNormalLutSize);

    // Antisymmetry: r and ~r give exact opposite deviates.
    for (uint32_t r : {0U, 1U, 7U, 1024U, 65535U, 0x12345678U, 0x7FFFFFFFU}) {
        const float z_neg = dts::rng::normal_from_lut(r, lut.data(), 0.0F, 1.0F);
        const float z_pos = dts::rng::normal_from_lut(~r, lut.data(), 0.0F, 1.0F);
        REQUIRE(z_neg == -z_pos);
    }

    // Extreme positive tail exceeds +4.3255 sigma (no loki truncation bug) and
    // agrees with exact Gaussian survival out past 5.5 sigma.
    const float z_max =
        dts::rng::normal_from_lut(0xFFFFFFFFU, lut.data(), 0.0F, 1.0F);
    REQUIRE(z_max > 6.2F);

    // Check q values corresponding to 4.5, 5.0, 5.5 sigma.
    for (double target_z : {4.2, 4.5, 5.0, 5.5}) {
        const double p = 0.5 * std::erfc(target_z / std::sqrt(2.0));
        const auto q = static_cast<uint32_t>(std::max(0.0, (p * std::ldexp(1.0, 33) - 1.0) * 0.5));
        const float z_est = dts::rng::normal_from_lut(~q, lut.data(), 0.0F, 1.0F);
        const double p_exact = (2.0 * static_cast<double>(q) + 1.0) * std::ldexp(1.0, -33);
        const double z_ref   = dts::rng::upper_normal_quantile_f64(p_exact);
        REQUIRE(static_cast<double>(z_est) == Approx(z_ref).margin(2e-5));
    }
}

TEST_CASE("derive_seed avoids XOR role collisions", "[rng]") {
    const uint64_t s1 = dts::rng::derive_seed(100ULL, 1ULL);
    const uint64_t s2 = dts::rng::derive_seed(101ULL, 0ULL);
    REQUIRE(s1 != s2);
    const uint64_t s3 = dts::rng::derive_seed(0x10ULL, 0x01ULL);
    const uint64_t s4 = dts::rng::derive_seed(0x11ULL, 0x00ULL);
    REQUIRE(s3 != s4);
}

TEST_CASE("fast_math is_finite detects NaN/Inf even under -ffast-math", "[math]") {
    REQUIRE(dts::utils::is_finite(1.0F));
    volatile uint32_t inf_bits = 0x7F800000U;
    volatile uint32_t nan_bits = 0x7FC00000U;
    float f_inf                = 0.0F;
    float f_nan                = 0.0F;
    const uint32_t ib          = inf_bits;
    const uint32_t nb          = nan_bits;
    std::memcpy(&f_inf, &ib, sizeof(f_inf));
    std::memcpy(&f_nan, &nb, sizeof(f_nan));
    REQUIRE_FALSE(dts::utils::is_finite(f_inf));
    REQUIRE_FALSE(dts::utils::is_finite(f_nan));
    REQUIRE(dts::utils::is_nan(f_nan));
}

TEST_CASE("Mirrored log-odds widths and erf profile properties", "[widths]") {
    const auto w64 = dts::generate_box_widths(64, 0.3, 1.5);
    REQUIRE(w64 == std::vector<dts::SizeType>{1, 2, 3, 4, 5, 7, 9, 12, 16, 19});

    const auto w256 = dts::generate_box_widths(256, 0.3, 1.5);
    REQUIRE(w256.size() == 14);
    REQUIRE(w256.front() == 1);
    REQUIRE(w256.back() == 76);

    // Wide duty cycle symmetry
    const auto w_wide = dts::generate_box_widths(64, 0.8, 1.5);
    REQUIRE(w_wide.back() == 51);
    const auto plan = dts::build_canonical_widths(w_wide, 64);
    REQUIRE(plan.has_wide);
    REQUIRE(plan.max_k <= 32);

    std::vector<float> prof(64, 0.0F);
    dts::fill_erf_profile(prof, 64, 0.1F, 0.5F);
    double l2 = 0.0;
    for (float x : prof) {
        l2 += static_cast<double>(x) * static_cast<double>(x);
    }
    REQUIRE(l2 == Approx(1.0).margin(1e-5));
    const float s0 = dts::compute_profile_s0(prof, w64);
    REQUIRE(s0 > 0.8F);
    REQUIRE(s0 <= 1.01F);
}

TEST_CASE("Batched normal draws equal draws in short pieces", "[rng]") {
    constexpr dts::SizeType kDraws = 100003;
    std::vector<float> whole(kDraws);
    std::vector<float> pieces(kDraws);
    auto a = dts::rng::make_keyed_pcg32(5ULL, 1U, 2U, 3U, 4U, 6U);
    auto b = a;
    dts::rng::NormalSampler::generate(a, whole, 0.5F, 2.0F);
    // Three at a time never fills a vector lane.
    for (dts::SizeType i = 0; i < kDraws; i += 3) {
        const auto n = std::min<dts::SizeType>(3, kDraws - i);
        dts::rng::NormalSampler::generate(
            b, std::span(pieces).subspan(i, n), 0.5F, 2.0F);
    }
    REQUIRE(whole == pieces);
    REQUIRE(a() == b());
}
