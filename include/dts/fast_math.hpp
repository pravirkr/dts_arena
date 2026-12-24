#pragma once

/**
 * @file fast_math.hpp
 * @brief IEEE-754 finite/NaN checks that remain valid under -ffast-math
 * (including Clang 23 -ffinite-math-only).
 */

#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace dts::utils {

namespace detail {
template <typename U, typename F>
[[nodiscard]] constexpr U opaque_float_bits(const F& x) noexcept {
    if (std::is_constant_evaluated()) {
        return std::bit_cast<U>(x);
    }
    U bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    volatile U v = bits;
    return v;
}
} // namespace detail

[[nodiscard]] constexpr bool is_finite(const float& x) noexcept {
    const auto bits = detail::opaque_float_bits<uint32_t>(x);
    return (bits & 0x7F800000U) != 0x7F800000U;
}

[[nodiscard]] constexpr bool is_finite(const double& x) noexcept {
    const auto bits = detail::opaque_float_bits<uint64_t>(x);
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

[[nodiscard]] constexpr bool is_nan(const float& x) noexcept {
    return (detail::opaque_float_bits<uint32_t>(x) & 0x7FFFFFFFU) >
           0x7F800000U;
}

[[nodiscard]] constexpr bool is_nan(const double& x) noexcept {
    return (detail::opaque_float_bits<uint64_t>(x) &
            0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

[[nodiscard]] inline bool all_finite(std::span<const float> x) noexcept {
    uint32_t bad = 0;
    for (const float& v : x) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        bad |= static_cast<uint32_t>((bits & 0x7F800000U) == 0x7F800000U);
    }
    return bad == 0;
}

} // namespace dts::utils
