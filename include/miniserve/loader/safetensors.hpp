#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "miniserve/core/mapped_file.hpp"

namespace miniserve::safetensors {

enum class DType : std::uint8_t {
    kBool,
    kF4,
    kF6E2M3,
    kF6E3M2,
    kU8,
    kI8,
    kF8E5M2,
    kF8E4M3,
    kF8E8M0,
    kF8E4M3Fnuz,
    kF8E5M2Fnuz,
    kI16,
    kU16,
    kF16,
    kBF16,
    kI32,
    kU32,
    kF32,
    kC64,
    kF64,
    kI64,
    kU64,
};

std::uint32_t bits_per_element(DType dtype) noexcept;
std::string_view name_of(DType dtype) noexcept;

struct TensorInfo {
    DType dtype = DType::kF32;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0;  // offsets into the byte buffer, not the file
    std::uint64_t end = 0;

    std::uint64_t element_count() const noexcept;  // validated not to overflow
};

struct Index {
    std::map<std::string, TensorInfo, std::less<>> tensors;
    std::map<std::string, std::string, std::less<>> metadata;
    std::size_t data_start = 0;  // file offset of the byte buffer
};

/// Same limit as the reference implementation.
inline constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;
inline constexpr std::size_t kMaxRank = 8;

/// Validates a complete safetensors image and returns its index. Every byte of
/// the buffer after the header belongs to exactly one tensor. Throws
/// Error(invalid_format).
Index parse(std::span<const std::byte> file);

/// A validated, memory-mapped safetensors file.
class File {
public:
    explicit File(const std::string& path);

    const Index& index() const noexcept { return index_; }
    const TensorInfo& info(std::string_view name) const;  // throws if absent
    /// Raw little-endian bytes of one tensor. Not necessarily aligned.
    std::span<const std::byte> data(const TensorInfo& info) const noexcept;

private:
    MappedFile map_;
    Index index_;
};

}  // namespace miniserve::safetensors
