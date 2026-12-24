#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__CUDACC__)
#define DTS_HD __host__ __device__
#else
#define DTS_HD
#endif

namespace dts {

using SizeType  = std::size_t;
using IndexType = std::ptrdiff_t;

inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFU;

/// Execution backend selector.
enum class Exec : uint8_t {
    kCpu,
    kCuda,
};

inline Exec exec_from_string(std::string_view s) {
    if (s == "cpu") {
        return Exec::kCpu;
    }
    if (s == "cuda" || s == "gpu") {
        return Exec::kCuda;
    }
    throw std::invalid_argument(std::string("Unknown backend: ").append(s));
}

inline std::string exec_to_string(Exec e) {
    return e == Exec::kCuda ? "cuda" : "cpu";
}

/// CUDA RNG implementation selector (default: keyed_rng LUT for exact CPU==CUDA
/// bit-parity; philox: stock cuRAND Philox-10 for loki GPU timing comparison).
enum class CudaRngMode : uint8_t {
    kKeyedLut,
    kPhilox,
};

inline CudaRngMode cuda_rng_from_string(std::string_view s) {
    if (s == "keyed_lut" || s == "lut" || s == "keyed") {
        return CudaRngMode::kKeyedLut;
    }
    if (s == "philox" || s == "curand") {
        return CudaRngMode::kPhilox;
    }
    throw std::invalid_argument(std::string("Unknown cuda_rng: ").append(s));
}

/// Runtime and memory telemetry reported by every solver / evaluator call.
struct Telemetry {
    double solve_ms{0.0};
    uint64_t host_gpu_syncs{0};
    uint64_t peak_ram_bytes{0};
    uint64_t peak_vram_bytes{0};
};

} // namespace dts
