// Compares the tokenizer with what Hugging Face `tokenizers` produced, as
// recorded by tools/tokenizer_corpus.py. Records, little-endian:
//   *.bin     u32 text_bytes, text, u32 id_count, i32 ids   (encode)
//   *.decode  u32 id_count, i32 ids, u32 text_bytes, text   (decode)
// Usage: tokenizer_parity [--no-word-cache] tokenizer.json reference.bin...
//                         reference.decode...

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/core/mapped_file.hpp"
#include "miniserve/core/raw_clock.hpp"
#include "miniserve/core/utf8.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace {

using miniserve::Error;
using miniserve::ErrorCode;

constexpr int kMaxReported = 10;

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    bool done() const { return pos_ == bytes_.size(); }

    std::uint32_t u32() {
        std::uint32_t value = 0;
        std::memcpy(&value, take(4), 4);
        return value;
    }

    const void* take(std::size_t n) {
        if (n > bytes_.size() - pos_) {
            throw Error(ErrorCode::invalid_format, "truncated reference file");
        }
        const void* p = bytes_.data() + pos_;
        pos_ += n;
        return p;
    }

private:
    std::span<const std::byte> bytes_;
    std::size_t pos_ = 0;
};

std::string printable(std::string_view text) {
    std::string out;
    for (std::size_t pos = 0; pos < text.size() && out.size() < 300;) {
        const auto d = miniserve::utf8::decode(text, pos);
        std::array<char, 16> buffer{};
        std::snprintf(buffer.data(), buffer.size(),
                      d.codepoint >= 32 && d.codepoint < 127 ? "%c" : "\\u{%X}",
                      static_cast<unsigned>(d.codepoint));
        out += buffer.data();
        pos += d.length == 0 ? 1 : d.length;
    }
    return out;
}

std::string join(const std::vector<miniserve::TokenId>& ids) {
    std::string out;
    for (std::size_t i = 0; i < ids.size() && i < 60; ++i) {
        out += std::to_string(ids[i]) + " ";
    }
    return out;
}

// Returns the number of id sequences that do not decode to the reference text.
std::size_t check_decoding(const miniserve::Tokenizer& tokenizer, Reader& reader,
                           std::size_t& records) {
    std::size_t mismatches = 0;
    while (!reader.done()) {
        std::vector<miniserve::TokenId> ids(reader.u32());
        if (!ids.empty()) {
            std::memcpy(ids.data(), reader.take(ids.size() * 4), ids.size() * 4);
        }
        const std::uint32_t length = reader.u32();
        const std::string_view want(static_cast<const char*>(reader.take(length)), length);
        ++records;

        miniserve::StreamDecoder stream(tokenizer, false);
        std::string streamed;
        for (const auto id : ids) {
            streamed += stream.push(id);
        }
        streamed += stream.flush();
        if (tokenizer.decode(ids) != want || streamed != want) {
            if (++mismatches <= kMaxReported) {
                std::printf("DECODE MISMATCH %s\n  want %s\n", join(ids).c_str(),
                            printable(want).c_str());
            }
        }
    }
    return mismatches;
}

int run(std::span<char*> args) {
    std::size_t cache_entries = miniserve::kDefaultWordCacheEntries;
    if (!args.empty() && std::string_view(args.front()) == "--no-word-cache") {
        cache_entries = 0;
        args = args.subspan(1);
    }
    if (args.size() < 2) {
        std::fputs("usage: tokenizer_parity [--no-word-cache] tokenizer.json reference.bin...\n",
                   stderr);
        return 2;
    }
    const auto tokenizer = miniserve::Tokenizer::from_file(args.front(), cache_entries);

    std::size_t records = 0;
    std::size_t bytes = 0;
    std::size_t tokens = 0;
    std::size_t mismatches = 0;
    std::size_t stream_mismatches = 0;
    std::size_t decoded = 0;
    std::size_t decode_mismatches = 0;
    double seconds = 0;

    for (const char* path : args.subspan(1)) {
        const miniserve::MappedFile file(path);
        Reader reader(file.bytes());
        if (std::string_view(path).ends_with(".decode")) {
            decode_mismatches += check_decoding(tokenizer, reader, decoded);
            continue;
        }
        while (!reader.done()) {
            const std::uint32_t length = reader.u32();
            const std::string_view text(static_cast<const char*>(reader.take(length)), length);
            std::vector<miniserve::TokenId> want(reader.u32());
            if (!want.empty()) {
                std::memcpy(want.data(), reader.take(want.size() * 4), want.size() * 4);
            }

            const auto start = miniserve::RawClock::now();
            const auto got = tokenizer.encode(text);
            seconds += std::chrono::duration<double>(miniserve::RawClock::now() - start).count();

            ++records;
            bytes += text.size();
            tokens += got.size();
            if (got != want) {
                if (++mismatches <= kMaxReported) {
                    std::printf("MISMATCH %s\n  want %s\n  got  %s\n", printable(text).c_str(),
                                join(want).c_str(), join(got).c_str());
                }
                continue;
            }
            // Streaming the same ids must give the same text as decoding them at once.
            miniserve::StreamDecoder stream(tokenizer, false);
            std::string streamed;
            for (const auto id : got) {
                streamed += stream.push(id);
            }
            streamed += stream.flush();
            if (streamed != tokenizer.decode(got)) {
                ++stream_mismatches;
            }
        }
    }

    std::printf("%zu texts, %.1f MB, %zu tokens, %zu id mismatches, %zu stream mismatches\n",
                records, static_cast<double>(bytes) / 1e6, tokens, mismatches, stream_mismatches);
    std::printf("%zu id sequences decoded, %zu mismatches\n", decoded, decode_mismatches);
    std::printf("encode: %.1f MB/s, %.2f M tokens/s (one thread)\n",
                static_cast<double>(bytes) / 1e6 / seconds,
                static_cast<double>(tokens) / 1e6 / seconds);
    const bool clean = mismatches == 0 && stream_mismatches == 0 && decode_mismatches == 0;
    return clean && records > 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(std::span<char*>(argv, static_cast<std::size_t>(argc)).subspan(1));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 2;
    }
}
