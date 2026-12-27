#include <cstddef>
#include <cstdint>
#include <span>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/safetensors.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::span<const std::byte> file(reinterpret_cast<const std::byte*>(data), size);
    try {
        const auto index = miniserve::safetensors::parse(file);
        // Whatever is accepted must stay inside the file.
        for (const auto& [name, info] : index.tensors) {
            if (info.begin > info.end || info.end > size - index.data_start) {
                __builtin_trap();
            }
        }
    } catch (const miniserve::Error&) {
    }
    return 0;
}
