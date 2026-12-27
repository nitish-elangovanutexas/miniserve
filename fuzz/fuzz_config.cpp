#include <cstddef>
#include <cstdint>
#include <string_view>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/config.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    try {
        const auto config = miniserve::parse_model_config(text);
        if (config.num_heads == 0 || config.head_dim() == 0) {
            __builtin_trap();
        }
    } catch (const miniserve::Error&) {
    }
    try {
        miniserve::parse_eos_token_ids(text);
    } catch (const miniserve::Error&) {
    }
    return 0;
}
