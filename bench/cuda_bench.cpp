// The CUDA matrix kernels on their own, at the shapes the models use.
//
//   miniserve-cuda-bench [FILTER]
//
// Prints one JSON record per shape and kernel, like miniserve-bench. Needs a GPU.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels.hpp"
#include "measure.hpp"

namespace {

namespace cuda = miniserve::cuda;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename T>
T* allocate(std::size_t count) {
    void* memory = nullptr;
    check(cudaMalloc(&memory, count * sizeof(T)));
    check(cudaMemset(memory, 0, count * sizeof(T)));
    return static_cast<T*>(memory);
}

struct Shape {
    const char* name;
    int rows;
    int out;
    int in;
};

void run(const std::string& filter) {
    miniserve::bench::MeasureOptions options;
    options.filter = filter;
    // rows is what matmul is given: a single decoding sequence still costs a
    // whole tile. The widths are those of the 0.5B and 1.5B models.
    const std::vector<Shape> shapes = {
        {"q_896_rows16", 16, 896, 896},          {"q_896_rows256", 256, 896, 896},
        {"gate_4864_rows16", 16, 4864, 896},     {"gate_4864_rows256", 256, 4864, 896},
        {"gate_8960_rows16", 16, 8960, 1536},    {"gate_8960_rows256", 256, 8960, 1536},
        {"lm_head_896_rows16", 16, 151936, 896}, {"lm_head_1536_rows16", 16, 151936, 1536},
    };
    const std::vector<std::pair<const char*, cuda::Matmul>> kernels = {
        {"naive", cuda::Matmul::kNaive},
        {"tiled", cuda::Matmul::kTiled},
        {"tensor", cuda::Matmul::kTensor},
    };
    for (const Shape& shape : shapes) {
        const auto rows = static_cast<std::size_t>(shape.rows);
        const auto out = static_cast<std::size_t>(shape.out);
        const auto in = static_cast<std::size_t>(shape.in);
        auto* x = allocate<cuda::Half>(rows * in);
        auto* w = allocate<cuda::Half>(out * in);
        auto* y = allocate<float>(rows * out);
        const double flops = 2.0 * shape.rows * shape.out * shape.in;
        for (const auto& kernel : kernels) {
            const auto [name, how] = kernel;
            const cuda::Matmul matmul = how;
            miniserve::bench::measure(
                options, std::string(shape.name) + "_" + name, flops, "flop", [&] {
                    cuda::matmul(matmul, x, w, y, shape.rows, shape.out, shape.in, nullptr);
                    check(cudaGetLastError());
                    check(cudaDeviceSynchronize());
                });
        }
        check(cudaFree(x));
        check(cudaFree(w));
        check(cudaFree(y));
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc > 1 ? argv[1] : "");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
