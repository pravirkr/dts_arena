#include <array>
#include <cstdint>
#include <cstring>
#include <span>

#include "dts/keyed_rng.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace dts::rng {

namespace {

// Vector forms of PCG32 and normal_from_lut(): the same operations and
// roundings, kWords output words at a time.
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#define DTS_SIMD_NORMAL
struct NormalLanes {
    static constexpr SizeType kWords = 16;
    using States                     = __m512i; // 8 LCG states

    static States load(const uint64_t* s) { return _mm512_loadu_si512(s); }
    static States step(States s, uint64_t mult, uint64_t inc) {
        const __m512i a = _mm512_set1_epi64(static_cast<int64_t>(mult));
        const __m512i c = _mm512_set1_epi64(static_cast<int64_t>(inc));
        return _mm512_add_epi64(_mm512_mullo_epi64(s, a), c);
    }
    static __m256i outputs(States s) {
        const __m512i x = _mm512_srli_epi64(
            _mm512_xor_si512(_mm512_srli_epi64(s, 18), s), 27);
        return _mm256_rorv_epi32(
            _mm512_cvtepi64_epi32(x),
            _mm512_cvtepi64_epi32(_mm512_srli_epi64(s, 59)));
    }
    /// Stores the words of @p s0 and @p s1, and their normals unless one of
    /// them is in a tail cell (returns false).
    static bool draw(States s0,
                     States s1,
                     const float* lut,
                     float mean,
                     float stddev,
                     uint32_t* words,
                     float* out) {
        const __m512i r = _mm512_inserti64x4(
            _mm512_castsi256_si512(outputs(s0)), outputs(s1), 1);
        _mm512_storeu_si512(words, r);
        const __m512i positive = _mm512_srai_epi32(r, 31);
        const __m512i q        = _mm512_xor_si512(r, positive);
        const __m512i cell     = _mm512_srli_epi32(q, kNormalFracBits);
        if (_mm512_cmplt_epi32_mask(cell,
                                    _mm512_set1_epi32(kNormalTailCells)) != 0) {
            return false;
        }
        const __m512i frac = _mm512_or_si512(
            _mm512_slli_epi32(_mm512_and_si512(q, _mm512_set1_epi32(kFracMask)),
                              1),
            _mm512_set1_epi32(1));
        const __m512 lo = _mm512_i32gather_ps(cell, lut, 4);
        const __m512 hi = _mm512_i32gather_ps(cell, lut + 1, 4);
        const __m512 z  = _mm512_fmadd_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(frac), _mm512_set1_ps(kFracScale)),
            _mm512_sub_ps(hi, lo), lo);
        const __m512i sign =
            _mm512_andnot_si512(positive, _mm512_set1_epi32(INT32_MIN));
        _mm512_storeu_ps(
            out, _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_xor_si512(
                                     _mm512_castps_si512(z), sign)),
                                 _mm512_set1_ps(stddev), _mm512_set1_ps(mean)));
        return true;
    }

    static constexpr int32_t kFracMask = (1 << kNormalFracBits) - 1;
    static constexpr float kFracScale =
        1.0F / static_cast<float>(2U << kNormalFracBits);
};
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define DTS_SIMD_NORMAL
struct NormalLanes {
    static constexpr SizeType kWords = 8;
    using States                     = __m256i; // 4 LCG states

    static States load(const uint64_t* s) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    }
    static States step(States s, uint64_t mult, uint64_t inc) {
        // The low 64 bits of a 64 x 64 bit product, from 32 bit halves.
        const __m256i a = _mm256_set1_epi64x(static_cast<int64_t>(mult));
        const __m256i c = _mm256_set1_epi64x(static_cast<int64_t>(inc));
        const __m256i cross =
            _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(s, 32), a),
                             _mm256_mul_epu32(s, _mm256_srli_epi64(a, 32)));
        return _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(s, a),
                                                 _mm256_slli_epi64(cross, 32)),
                                c);
    }
    /// See the AVX-512 version.
    static bool draw(States s0,
                     States s1,
                     const float* lut,
                     float mean,
                     float stddev,
                     uint32_t* words,
                     float* out) {
        const auto shifted = [](States s) {
            return _mm256_srli_epi64(
                _mm256_xor_si256(_mm256_srli_epi64(s, 18), s), 27);
        };
        // The low halves of the 64 bit lanes of two registers, in order.
        const auto low_halves = [](__m256i a, __m256i b) {
            return _mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a),
                                                      _mm256_castsi256_ps(b),
                                                      _MM_SHUFFLE(2, 0, 2, 0))),
                _MM_SHUFFLE(3, 1, 2, 0));
        };
        const __m256i x = low_halves(shifted(s0), shifted(s1));
        const __m256i rot =
            low_halves(_mm256_srli_epi64(s0, 59), _mm256_srli_epi64(s1, 59));
        const __m256i r = _mm256_or_si256(
            _mm256_srlv_epi32(x, rot),
            _mm256_sllv_epi32(
                x,
                _mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(), rot),
                                 _mm256_set1_epi32(31))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(words), r);
        const __m256i positive = _mm256_srai_epi32(r, 31);
        const __m256i q        = _mm256_xor_si256(r, positive);
        const __m256i cell     = _mm256_srli_epi32(q, kNormalFracBits);
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(
                _mm256_set1_epi32(kNormalTailCells), cell)) != 0) {
            return false;
        }
        const __m256i frac = _mm256_or_si256(
            _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(kFracMask)),
                              1),
            _mm256_set1_epi32(1));
        const __m256 lo = _mm256_i32gather_ps(lut, cell, 4);
        const __m256 hi = _mm256_i32gather_ps(lut + 1, cell, 4);
        const __m256 z  = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(frac), _mm256_set1_ps(kFracScale)),
            _mm256_sub_ps(hi, lo), lo);
        const __m256i sign =
            _mm256_andnot_si256(positive, _mm256_set1_epi32(INT32_MIN));
        _mm256_storeu_ps(
            out, _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_xor_si256(
                                     _mm256_castps_si256(z), sign)),
                                 _mm256_set1_ps(stddev), _mm256_set1_ps(mean)));
        return true;
    }

    static constexpr int32_t kFracMask = (1 << kNormalFracBits) - 1;
    static constexpr float kFracScale =
        1.0F / static_cast<float>(2U << kNormalFracBits);
};
#endif

} // namespace

void NormalSampler::generate(PCG32& rng,
                             std::span<float> out,
                             float mean,
                             float stddev) noexcept {
    const float* lut_ptr = lut().data();
    SizeType i           = 0;
#ifdef DTS_SIMD_NORMAL
    // Lane j starts j words ahead, and every lane then jumps kWords words at
    // a time: kWords steps of the LCG are one step of another.
    constexpr SizeType kWords = NormalLanes::kWords;
    if (out.size() >= kWords) {
        std::array<uint64_t, kWords> start{};
        uint64_t state = rng.state();
        uint64_t mult  = 1;
        uint64_t inc   = 0;
        for (uint64_t& s : start) {
            s     = state;
            state = (state * PCG32::kMult) + rng.increment();
            inc   = (inc * PCG32::kMult) + rng.increment();
            mult *= PCG32::kMult;
        }
        auto s0 = NormalLanes::load(start.data());
        auto s1 = NormalLanes::load(start.data() + (kWords / 2));
        std::array<uint32_t, kWords> words{};
        for (; i + kWords <= out.size(); i += kWords) {
            if (!NormalLanes::draw(s0, s1, lut_ptr, mean, stddev, words.data(),
                                   out.data() + i)) {
                for (SizeType j = 0; j < kWords; ++j) {
                    out[i + j] =
                        normal_from_lut(words[j], lut_ptr, mean, stddev);
                }
            }
            s0 = NormalLanes::step(s0, mult, inc);
            s1 = NormalLanes::step(s1, mult, inc);
        }
        std::memcpy(&state, &s0, sizeof(state)); // the first lane
        rng.set_state(state);
    }
#endif
    for (; i < out.size(); ++i) {
        out[i] = normal_from_lut(rng(), lut_ptr, mean, stddev);
    }
}

} // namespace dts::rng
