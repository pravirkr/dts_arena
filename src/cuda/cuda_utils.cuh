#pragma once

#include <cstdio>
#include <cuda_runtime.h>
#include <exception>
#include <stdexcept>
#include <string>

namespace dts::cuda {

class CudaException final : public std::runtime_error {
public:
    CudaException(cudaError_t err, const char* msg, const char* file, int line)
        : std::runtime_error(std::string(msg) + " (" +
                             cudaGetErrorString(err) + ") at " + file + ":" +
                             std::to_string(line)),
          m_err(err) {}

    [[nodiscard]] cudaError_t error() const noexcept { return m_err; }

private:
    cudaError_t m_err;
};

inline void check_cuda(cudaError_t err,
                       const char* msg,
                       const char* file = __builtin_FILE(),
                       int line         = __builtin_LINE()) {
    if (err != cudaSuccess) {
        throw CudaException(err, msg, file, line);
    }
}

inline void check_last_cuda_error(const char* kernel_name,
                                  const char* file = __builtin_FILE(),
                                  int line         = __builtin_LINE()) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw CudaException(err, kernel_name, file, line);
    }
}

class CudaSetDeviceGuard {
public:
    explicit CudaSetDeviceGuard(int device_id) {
        check_cuda(cudaGetDevice(&m_prev_device), "cudaGetDevice failed");
        if (m_prev_device != device_id) {
            check_cuda(cudaSetDevice(device_id), "cudaSetDevice failed");
            m_changed = true;
        }
    }

    ~CudaSetDeviceGuard() noexcept {
        if (m_changed) {
            (void)cudaSetDevice(m_prev_device);
        }
    }

    CudaSetDeviceGuard(const CudaSetDeviceGuard&)            = delete;
    CudaSetDeviceGuard& operator=(const CudaSetDeviceGuard&) = delete;

private:
    int m_prev_device{0};
    bool m_changed{false};
};

class CudaStream {
public:
    CudaStream() {
        // Blocking: ordered with the default stream, which Thrust uses to
        // allocate and fill its vectors.
        check_cuda(cudaStreamCreate(&m_stream), "cudaStreamCreate failed");
    }

    ~CudaStream() noexcept {
        if (m_stream != nullptr) {
            (void)cudaStreamDestroy(m_stream);
        }
    }

    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return m_stream; }
    operator cudaStream_t() const noexcept { return m_stream; }

private:
    cudaStream_t m_stream{nullptr};
};

template <typename F>
void free_on_device(int device_id, F&& release) noexcept {
    try {
        const CudaSetDeviceGuard guard(device_id);
        std::forward<F>(release)();
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "dts::cuda: failed to release device %d memory: %s\n",
                     device_id, e.what());
    }
}

} // namespace dts::cuda
