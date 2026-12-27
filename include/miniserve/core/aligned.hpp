#pragma once

#include <cstddef>
#include <new>
#include <vector>

namespace miniserve {

/// Cache-line alignment, also enough for any SIMD load up to 512 bits.
inline constexpr std::size_t kAlignment = 64;

template <typename T>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U>& /*other*/) noexcept {}

    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{kAlignment}));
    }
    void deallocate(T* p, std::size_t /*n*/) noexcept {
        ::operator delete(p, std::align_val_t{kAlignment});
    }

    template <typename U>
    bool operator==(const AlignedAllocator<U>& /*other*/) const noexcept {
        return true;
    }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;

}  // namespace miniserve
