// Chooses a kernel set at run time from what the CPU reports.

#include <algorithm>
#include <cstdlib>
#include <string>

#include "miniserve/core/error.hpp"
#include "miniserve/model/kernels.hpp"

namespace miniserve {

#if defined(__x86_64__)
std::unique_ptr<Kernels> make_avx2_kernels(KernelOptions options);
#endif

namespace {

bool cpu_has_avx2_and_fma() {
#if defined(__x86_64__)
    // These also check that the operating system saves the AVX registers.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

}  // namespace

std::vector<std::string_view> supported_kernels() {
    std::vector<std::string_view> names = {"scalar"};
    if (cpu_has_avx2_and_fma()) {
        names.emplace_back("avx2");
    }
    return names;
}

std::unique_ptr<Kernels> make_kernels(std::string_view name, KernelOptions options) {
    if (name.empty()) {
        // getenv is only unsafe alongside setenv, which this library never calls.
        const char* requested = std::getenv("MINISERVE_KERNELS");  // NOLINT(concurrency-mt-unsafe)
        name = requested != nullptr ? requested : "";
    }
    const std::vector<std::string_view> names = supported_kernels();
    if (name.empty()) {
        name = names.back();
    }
    if (std::find(names.begin(), names.end(), name) == names.end()) {
        throw Error(ErrorCode::unsupported,
                    "kernel set \"" + std::string(name) + "\" is not available on this machine");
    }
#if defined(__x86_64__)
    if (name == "avx2") {
        if (options.depth_block == 0) {
            throw Error(ErrorCode::invalid_argument, "depth block must be positive");
        }
        return make_avx2_kernels(options);
    }
#endif
    return make_scalar_kernels(options);
}

}  // namespace miniserve
