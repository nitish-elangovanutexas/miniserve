#pragma once

// Writes small random-weight models and raw safetensors images for tests, so
// that loader and engine tests need neither Python nor a download.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "miniserve/loader/config.hpp"

namespace miniserve::testing {

/// An 8-byte length, the header text and `data_bytes` zero bytes.
std::vector<std::byte> safetensors_image(const std::string& header, std::size_t data_bytes);

/// A directory that is removed when the object goes out of scope.
class TempDir {
public:
    TempDir();
    ~TempDir();
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::string path() const { return path_.string(); }
    void write(const std::string& name, const std::string& contents) const;
    void write(const std::string& name, const std::vector<std::byte>& contents) const;

private:
    std::filesystem::path path_;
};

struct TinyModelSpec {
    std::size_t hidden = 32;
    std::size_t intermediate = 64;
    std::size_t layers = 2;
    std::size_t heads = 4;
    std::size_t kv_heads = 2;
    std::size_t vocab = 97;
    std::uint64_t seed = 1;
    bool tied = true;  // false adds a separate lm_head
};

std::string tiny_config_json(const TinyModelSpec& spec);

/// Writes config.json and model.safetensors (FP32) with random weights.
void write_tiny_model(const TempDir& dir, const TinyModelSpec& spec);

}  // namespace miniserve::testing
