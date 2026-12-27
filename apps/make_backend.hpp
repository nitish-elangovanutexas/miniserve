// How the apps choose what runs the model.

#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/cpu_backend.hpp"
#ifdef MINISERVE_HAS_CUDA
#include "miniserve/cuda/cuda_backend.hpp"
#endif

namespace miniserve::apps {

struct LoadedBackend {
    std::unique_ptr<Backend> backend;
    std::string description;  // what it computes with, for the log
};

/// `which` is "cpu", with the named kernel set, or "cuda".
inline LoadedBackend make_backend(std::string_view which, const std::string& model,
                                  const std::string& kernel_set, ThreadPool* pool) {
    if (which == "cpu") {
        auto kernels = make_kernels(kernel_set, {.pool = pool});
        const std::string name(kernels->name());
        return {std::make_unique<CpuBackend>(ModelFile(model), std::move(kernels)),
                name + " kernels"};
    }
    if (which == "cuda") {
#ifdef MINISERVE_HAS_CUDA
        return {make_cuda_backend(ModelFile(model)), "CUDA"};
#else
        throw Error(ErrorCode::invalid_argument, "built without CUDA (MINISERVE_CUDA=ON)");
#endif
    }
    throw Error(ErrorCode::invalid_argument, "--backend is cpu or cuda");
}

}  // namespace miniserve::apps
