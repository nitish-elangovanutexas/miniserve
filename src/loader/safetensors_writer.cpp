#include "miniserve/loader/safetensors_writer.hpp"

#include <cstdio>
#include <memory>
#include <set>
#include <string_view>

#include "miniserve/core/error.hpp"

namespace miniserve::safetensors {
namespace {

std::string quoted(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            constexpr std::string_view kHex = "0123456789abcdef";
            out += "\\u00";
            out += kHex[static_cast<unsigned char>(c) >> 4U];
            out += kHex[static_cast<unsigned char>(c) & 0xFU];
        } else {
            out += c;
        }
    }
    return out + '"';
}

std::string header_of(std::span<const Tensor> tensors,
                      const std::map<std::string, std::string>& metadata) {
    std::string header = "{";
    const auto comma = [&header] {
        if (header.size() > 1) {
            header += ',';
        }
    };
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        for (const auto& [key, value] : metadata) {
            header += (header.back() == '{' ? "" : ",") + quoted(key) + ':' + quoted(value);
        }
        header += '}';
    }
    std::set<std::string_view> names;
    std::uint64_t offset = 0;
    for (const Tensor& tensor : tensors) {
        std::uint64_t bits = bits_per_element(tensor.dtype);
        std::string shape;
        for (const std::uint64_t dim : tensor.shape) {
            bits *= dim;
            shape += (shape.empty() ? "" : ",") + std::to_string(dim);
        }
        if (bits % 8 != 0 || bits / 8 != tensor.data.size() || !names.insert(tensor.name).second ||
            tensor.name == "__metadata__") {
            throw Error(ErrorCode::invalid_argument,
                        "safetensors writer: bad tensor \"" + tensor.name + "\"");
        }
        comma();
        header += quoted(tensor.name) + ":{\"dtype\":" + quoted(name_of(tensor.dtype)) +
                  ",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + tensor.data.size()) + "]}";
        offset += tensor.data.size();
    }
    header += '}';
    // Aligns the data for readers that map the file.
    header.append((8 - header.size() % 8) % 8, ' ');
    return header;
}

}  // namespace

void write(const std::string& path, std::span<const Tensor> tensors,
           const std::map<std::string, std::string>& metadata) {
    const std::string header = header_of(tensors, metadata);
    const std::string partial = path + ".partial";
    const auto fail = [&](const char* what) {
        std::remove(partial.c_str());
        throw Error(ErrorCode::io, "safetensors writer: " + std::string(what) + " " + partial);
    };
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(partial.c_str(), "wb"),
                                                         &std::fclose);
    if (file == nullptr) {
        fail("cannot create");
    }
    const auto put = [&](const void* data, std::size_t size) {
        if (size != 0 && std::fwrite(data, 1, size, file.get()) != size) {
            fail("cannot write");
        }
    };
    const std::uint64_t length = header.size();  // little-endian host, checked by the reader
    put(&length, sizeof(length));
    put(header.data(), header.size());
    for (const Tensor& tensor : tensors) {
        put(tensor.data.data(), tensor.data.size());
    }
    if (std::fclose(file.release()) != 0 || std::rename(partial.c_str(), path.c_str()) != 0) {
        fail("cannot finish");
    }
}

}  // namespace miniserve::safetensors
