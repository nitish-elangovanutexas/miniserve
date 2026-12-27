#include <cstddef>
#include <cstdint>
#include <string_view>

#include "miniserve/core/error.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    try {
        const auto tokenizer = miniserve::Tokenizer::from_json(text);
        const auto ids = tokenizer.encode("the thin <|end|> caf\xC3\xA9 123 's  \n");
        tokenizer.decode(ids);
    } catch (const miniserve::Error&) {
    }
    return 0;
}
