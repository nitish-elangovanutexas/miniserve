#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "miniserve/loader/safetensors.hpp"

namespace miniserve::safetensors {

/// One tensor to be written. `data` must outlive the call.
struct Tensor {
    std::string name;
    DType dtype = DType::kF32;
    std::vector<std::uint64_t> shape;
    std::span<const std::byte> data;
};

/// Writes a safetensors file, laid out in the order given. The file appears
/// under `path` only once complete. Throws Error.
void write(const std::string& path, std::span<const Tensor> tensors,
           const std::map<std::string, std::string>& metadata = {});

}  // namespace miniserve::safetensors
