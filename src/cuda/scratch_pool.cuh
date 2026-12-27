#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/mr/allocator.h>
#include <thrust/mr/device_memory_resource.h>

#include "cuda/cuda_utils.cuh"

namespace dts::cuda {

/// Device memory of the scratch vectors of one engine. While someone holds
/// keep(), freed blocks stay allocated for the next vectors; otherwise they go
/// back to the device at once. A block is only handed on after its last user
/// synchronized its stream, or to work ordered behind it by the default stream.
class ScratchPool final
    : public thrust::mr::memory_resource<thrust::device_ptr<void>> {
public:
    explicit ScratchPool(int device_id) : m_device_id(device_id) {}

    ScratchPool(const ScratchPool&)            = delete;
    ScratchPool& operator=(const ScratchPool&) = delete;

    /// Keeps @p pool's freed blocks until the last returned handle goes.
    static std::shared_ptr<void> keep(std::shared_ptr<ScratchPool> pool) {
        {
            const std::lock_guard lock(pool->m_mutex);
            ++pool->m_holders;
        }
        ScratchPool* const raw = pool.get();
        return {raw, [pool = std::move(pool)](void*) { pool->drop(); }};
    }

    thrust::device_ptr<void> do_allocate(std::size_t bytes,
                                         std::size_t alignment) override {
        const std::lock_guard lock(m_mutex);
        // The smallest kept block that fits, unless it wastes over half.
        const auto it = m_kept.lower_bound(bytes);
        if (it != m_kept.end() && it->first <= 2 * bytes) {
            void* const block = it->second;
            m_used.emplace(block, it->first);
            m_kept.erase(it);
            return thrust::device_ptr<void>(block);
        }
        void* block = nullptr;
        try {
            block = upstream()->do_allocate(bytes, alignment).get();
        } catch (...) {
            if (m_kept.empty()) {
                throw;
            }
            free_kept();
            block = upstream()->do_allocate(bytes, alignment).get();
        }
        m_used.emplace(block, bytes);
        return thrust::device_ptr<void>(block);
    }

    void do_deallocate(thrust::device_ptr<void> block,
                       std::size_t bytes,
                       std::size_t alignment) override {
        const std::lock_guard lock(m_mutex);
        const auto it = m_used.find(block.get());
        if (it != m_used.end()) {
            bytes = it->second;
            m_used.erase(it);
        }
        if (m_holders > 0) {
            m_kept.emplace(bytes, block.get());
        } else {
            upstream()->do_deallocate(Upstream::pointer(block.get()), bytes,
                                      alignment);
        }
    }

private:
    using Upstream = thrust::device_memory_resource;
    static Upstream* upstream() {
        return thrust::mr::get_global_resource<Upstream>();
    }

    void drop() noexcept {
        const std::lock_guard lock(m_mutex);
        if (--m_holders == 0) {
            free_on_device(m_device_id, [this] { free_kept(); });
        }
    }

    void free_kept() {
        for (const auto& [bytes, block] : m_kept) {
            upstream()->do_deallocate(Upstream::pointer(block), bytes,
                                      alignof(std::max_align_t));
        }
        m_kept.clear();
    }

    int m_device_id;
    std::mutex m_mutex;
    std::size_t m_holders{0};
    std::multimap<std::size_t, void*> m_kept; ///< by size
    std::unordered_map<void*, std::size_t> m_used; ///< size of a block
};

template <typename T>
using ScratchAllocator = thrust::mr::allocator<T, ScratchPool>;
template <typename T>
using ScratchVector = thrust::device_vector<T, ScratchAllocator<T>>;

} // namespace dts::cuda
