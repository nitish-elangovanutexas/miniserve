#include "miniserve/loader/safetensors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"

namespace miniserve::safetensors {
namespace {

static_assert(std::endian::native == std::endian::little, "safetensors data is little-endian");

constexpr std::size_t kLengthBytes = 8;

struct DTypeRow {
    DType dtype;
    std::string_view name;
    std::uint32_t bits;
};

constexpr std::array<DTypeRow, 22> kDTypes = {{
    {DType::kBool, "BOOL", 8},
    {DType::kF4, "F4", 4},
    {DType::kF6E2M3, "F6_E2M3", 6},
    {DType::kF6E3M2, "F6_E3M2", 6},
    {DType::kU8, "U8", 8},
    {DType::kI8, "I8", 8},
    {DType::kF8E5M2, "F8_E5M2", 8},
    {DType::kF8E4M3, "F8_E4M3", 8},
    {DType::kF8E8M0, "F8_E8M0", 8},
    {DType::kF8E4M3Fnuz, "F8_E4M3FNUZ", 8},
    {DType::kF8E5M2Fnuz, "F8_E5M2FNUZ", 8},
    {DType::kI16, "I16", 16},
    {DType::kU16, "U16", 16},
    {DType::kF16, "F16", 16},
    {DType::kBF16, "BF16", 16},
    {DType::kI32, "I32", 32},
    {DType::kU32, "U32", 32},
    {DType::kF32, "F32", 32},
    {DType::kC64, "C64", 64},
    {DType::kF64, "F64", 64},
    {DType::kI64, "I64", 64},
    {DType::kU64, "U64", 64},
}};

[[noreturn]] void invalid(const std::string& what) {
    throw Error(ErrorCode::invalid_format, "safetensors: " + what);
}

std::uint64_t read_length(std::span<const std::byte> file) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < kLengthBytes; ++i) {
        value |= std::to_integer<std::uint64_t>(file[i]) << (8U * i);
    }
    return value;
}

DType parse_dtype(const std::string& name) {
    for (const DTypeRow& row : kDTypes) {
        if (row.name == name) {
            return row.dtype;
        }
    }
    invalid("unknown dtype \"" + name + "\"");
}

std::uint64_t non_negative(const json::Value& v) {
    const std::int64_t i = v.as_int();
    if (i < 0) {
        invalid("negative size or offset");
    }
    return static_cast<std::uint64_t>(i);
}

// Size in bytes implied by dtype and shape. Rejects overflow, including overflow
// in the non-zero dimensions of an empty tensor (callers derive strides from them).
std::uint64_t byte_size(const TensorInfo& info, const std::string& name) {
    std::uint64_t bits = bits_per_element(info.dtype);
    bool empty = false;
    for (const std::uint64_t dim : info.shape) {
        if (dim == 0) {
            empty = true;
            continue;
        }
        if (bits > std::numeric_limits<std::uint64_t>::max() / dim) {
            invalid("size overflow in tensor \"" + name + "\"");
        }
        bits *= dim;
    }
    if (empty) {
        return 0;
    }
    if (bits % 8 != 0) {
        invalid("tensor \"" + name + "\" does not fill whole bytes");
    }
    return bits / 8;
}

TensorInfo parse_tensor(const std::string& name, const json::Value& value) {
    if (value.as_object().size() != 3) {
        invalid("tensor \"" + name + "\" must have exactly dtype, shape and data_offsets");
    }
    TensorInfo info;
    info.dtype = parse_dtype(value.at("dtype").as_string());
    const json::Array& shape = value.at("shape").as_array();
    if (shape.size() > kMaxRank) {
        invalid("tensor \"" + name + "\" has too many dimensions");
    }
    for (const json::Value& dim : shape) {
        info.shape.push_back(non_negative(dim));
    }
    const json::Array& offsets = value.at("data_offsets").as_array();
    if (offsets.size() != 2) {
        invalid("data_offsets of \"" + name + "\" must have two entries");
    }
    info.begin = non_negative(offsets[0]);
    info.end = non_negative(offsets[1]);
    if (info.end < info.begin) {
        invalid("data_offsets of \"" + name + "\" are reversed");
    }
    if (info.end - info.begin != byte_size(info, name)) {
        invalid("tensor \"" + name + "\" size does not match its dtype and shape");
    }
    return info;
}

void check_coverage(const Index& index, std::uint64_t buffer_size) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(index.tensors.size());
    for (const auto& [name, info] : index.tensors) {
        ranges.emplace_back(info.begin, info.end);
    }
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t next = 0;
    for (const auto& [begin, end] : ranges) {
        if (begin != next) {
            invalid("tensor data overlaps or leaves a hole");
        }
        next = end;
    }
    if (next != buffer_size) {
        invalid("tensor data does not cover the file exactly");
    }
}

}  // namespace

std::uint32_t bits_per_element(DType dtype) noexcept {
    return kDTypes[static_cast<std::size_t>(dtype)].bits;
}

std::string_view name_of(DType dtype) noexcept {
    return kDTypes[static_cast<std::size_t>(dtype)].name;
}

std::uint64_t TensorInfo::element_count() const noexcept {
    std::uint64_t count = 1;
    for (const std::uint64_t dim : shape) {
        count *= dim;
    }
    return count;
}

Index parse(std::span<const std::byte> file) {
    if (file.size() < kLengthBytes) {
        invalid("file shorter than the header length field");
    }
    const std::uint64_t header_bytes = read_length(file);
    if (header_bytes > kMaxHeaderBytes || header_bytes > file.size() - kLengthBytes) {
        invalid("header length out of range");
    }
    std::string_view header(reinterpret_cast<const char*>(file.data()) + kLengthBytes,
                            static_cast<std::size_t>(header_bytes));
    if (header.empty() || header.front() != '{') {
        invalid("header must start with '{'");
    }
    // Only spaces may pad the header; the JSON parser alone would allow any whitespace.
    while (!header.empty() && header.back() == ' ') {
        header.remove_suffix(1);
    }
    if (header.empty() || header.back() != '}') {
        invalid("header must end with '}' and optional space padding");
    }

    const json::Value root = json::parse(header, {.max_depth = 4, .max_values = 4'000'000});

    Index index;
    index.data_start = kLengthBytes + static_cast<std::size_t>(header_bytes);
    for (const json::Member& member : root.as_object()) {
        if (member.key == "__metadata__") {
            for (const json::Member& entry : member.value.as_object()) {
                index.metadata.emplace(entry.key, entry.value.as_string());
            }
            continue;
        }
        index.tensors.emplace(member.key, parse_tensor(member.key, member.value));
    }
    check_coverage(index, file.size() - index.data_start);
    return index;
}

File::File(const std::string& path) : map_(path), index_(parse(map_.bytes())) {}

const TensorInfo& File::info(std::string_view name) const {
    const auto it = index_.tensors.find(name);
    if (it == index_.tensors.end()) {
        invalid("missing tensor \"" + std::string(name) + "\"");
    }
    return it->second;
}

std::span<const std::byte> File::data(const TensorInfo& info) const noexcept {
    return map_.bytes().subspan(index_.data_start + static_cast<std::size_t>(info.begin),
                                static_cast<std::size_t>(info.end - info.begin));
}

}  // namespace miniserve::safetensors
