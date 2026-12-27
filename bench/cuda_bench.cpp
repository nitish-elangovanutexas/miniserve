// The CUDA kernels on their own, at the shapes the models use.
//
//   miniserve-cuda-bench [FILTER]
//
// Prints one JSON record per shape and kernel, like miniserve-bench. Matrix
// multiplies are counted in flops; the rest in the values they produce. Needs a
// GPU.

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

// Times one launch, waiting for the device so that the time is the kernel's.
template <typename Launch>
void timed(const miniserve::bench::MeasureOptions& options, const std::string& name, double units,
           const char* unit, const Launch& launch) {
    miniserve::bench::measure(options, name, units, unit, [&] {
        launch();
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    });
}

// Everything but the matrix multiply, at the shapes of one layer of the 0.5B:
// for 16 rows (decoding a small batch) and 256 (reading prompts), with 512
// tokens of history behind each row. Attention values include the softmax.
void others(const miniserve::bench::MeasureOptions& options) {
    constexpr int kWidth = 896;
    constexpr int kMlp = 4864;
    constexpr int kHeads = 14;
    constexpr int kKvHeads = 2;
    constexpr int kDim = 64;
    constexpr int kBlockTokens = 16;
    constexpr int kLength = 512;
    constexpr int kBlocks = kLength / kBlockTokens;  // per row
    constexpr int kVocab = 151936;
    const cuda::KvLayout layout{kBlockTokens, kDim, 2LL * kKvHeads * kBlockTokens * kDim,
                                static_cast<long long>(kBlockTokens) * kDim};

    for (const int rows : {16, 256}) {
        const std::string suffix = "_rows" + std::to_string(rows);
        const auto n = static_cast<std::size_t>(rows);
        const std::size_t queries = n * kHeads * kDim;

        auto* table = allocate<cuda::Half>(static_cast<std::size_t>(kVocab) * kWidth);
        auto* tokens = allocate<int>(n);
        auto* x = allocate<float>(n * kMlp);
        auto* y = allocate<float>(n * kMlp);
        auto* weight = allocate<float>(kWidth);
        auto* half = allocate<cuda::Half>(n * kMlp);
        auto* q = allocate<float>(queries);
        auto* attended = allocate<cuda::Half>(queries);
        auto* cos = allocate<float>(n * (kDim / 2));
        auto* sin = allocate<float>(n * (kDim / 2));
        auto* kv =
            allocate<cuda::Half>(n * kBlocks * static_cast<std::size_t>(layout.block_elements));
        auto* blocks = allocate<int>(n * kBlocks);
        auto* spans = allocate<cuda::RowSpan>(n);
        auto* slots = allocate<long long>(n);
        auto* scores = allocate<float>(n * kHeads * kLength);
        std::vector<int> host_blocks(n * kBlocks);
        std::vector<cuda::RowSpan> host_spans(n);
        std::vector<long long> host_slots(n);
        std::vector<int> host_tokens(n);
        for (std::size_t i = 0; i < host_blocks.size(); ++i) {
            host_blocks[i] = static_cast<int>(i);
        }
        for (std::size_t r = 0; r < n; ++r) {
            host_spans[r] = {static_cast<int>(r) * kBlocks, kLength};
            host_slots[r] = static_cast<long long>(r) * kBlocks * layout.block_elements;
            host_tokens[r] = static_cast<int>((r * 7919) % kVocab);
        }
        check(cudaMemcpy(blocks, host_blocks.data(), host_blocks.size() * sizeof(int),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(spans, host_spans.data(), n * sizeof(cuda::RowSpan),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(slots, host_slots.data(), n * sizeof(long long), cudaMemcpyHostToDevice));
        check(cudaMemcpy(tokens, host_tokens.data(), n * sizeof(int), cudaMemcpyHostToDevice));

        timed(options, "embed_896" + suffix, rows * kWidth, "value",
              [&] { cuda::embed(table, tokens, y, rows, kWidth, nullptr); });
        timed(options, "rms_norm_896" + suffix, rows * kWidth, "value",
              [&] { cuda::rms_norm(x, nullptr, weight, 1e-6F, half, rows, kWidth, nullptr); });
        timed(options, "add_896" + suffix, rows * kWidth, "value",
              [&] { cuda::add(y, x, rows * kWidth, nullptr); });
        timed(options, "swiglu_4864" + suffix, rows * kMlp, "value",
              [&] { cuda::silu_mul(x, y, half, rows * kMlp, nullptr); });
        timed(options, "rope_queries_14x64" + suffix, static_cast<double>(queries), "value",
              [&] { cuda::rotate_queries(q, weight, cos, sin, rows, kHeads, kDim, nullptr); });
        timed(options, "rope_store_2x64" + suffix, rows * kKvHeads * kDim, "value", [&] {
            cuda::store(x, weight, cos, sin, kv, slots, rows, kKvHeads, kDim, layout.head_stride,
                        nullptr);
        });
        timed(options, "attention_scores_512" + suffix, static_cast<double>(n) * kHeads * kLength,
              "value", [&] {
                  cuda::attention_scores(q, kv, blocks, spans, scores, rows, kHeads,
                                         kHeads / kKvHeads, kLength, 0.125F, layout, nullptr);
              });
        timed(options, "attention_softmax_values_512" + suffix, static_cast<double>(queries),
              "value", [&] {
                  cuda::attention_values(scores, kv + kKvHeads * layout.head_stride, blocks, spans,
                                         attended, rows, kHeads, kHeads / kKvHeads, kLength, layout,
                                         nullptr);
              });

        for (void* memory :
             {static_cast<void*>(table), static_cast<void*>(tokens), static_cast<void*>(x),
              static_cast<void*>(y), static_cast<void*>(weight), static_cast<void*>(half),
              static_cast<void*>(q), static_cast<void*>(attended), static_cast<void*>(cos),
              static_cast<void*>(sin), static_cast<void*>(kv), static_cast<void*>(blocks),
              static_cast<void*>(spans), static_cast<void*>(slots), static_cast<void*>(scores)}) {
            check(cudaFree(memory));
        }
    }
}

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
    others(options);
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
