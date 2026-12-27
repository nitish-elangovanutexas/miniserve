#pragma once

#include <cstddef>
#include <span>
#include <string>

namespace miniserve {

/// Read-only memory mapping of a whole regular file. Move-only.
///
/// The file must not be truncated while mapped: the kernel would raise SIGBUS.
class MappedFile {
public:
    explicit MappedFile(const std::string& path);
    ~MappedFile();

    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }

private:
    void reset() noexcept;

    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};

/// Reads a whole file into a string, refusing files larger than `max_bytes`.
std::string read_text_file(const std::string& path, std::size_t max_bytes);

}  // namespace miniserve
