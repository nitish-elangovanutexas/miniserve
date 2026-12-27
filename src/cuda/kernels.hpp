// The device kernels of the CUDA backend, as host functions that launch them.
// Kept to C++17 and plain pointers, so that nvcc reads none of the engine's
// headers. All matrices are row-major; every pointer is device memory unless
// named host_. Launch errors are left for the caller to collect.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace miniserve::cuda {

using Half = std::uint16_t;  // IEEE binary16 bits

/// Matrix widths and depths must be multiples of this, and the row count given
/// to matmul too: it is the side of a tensor core tile.
inline constexpr int kTile = 16;

/// Threads of a block in the fixed-shape kernels. The order in which a sum is
/// reduced depends on it, so it never varies with the batch.
inline constexpr int kBlockThreads = 256;

enum class Matmul : std::uint8_t { kNaive, kTiled, kTensor };

/// y[r][o] = sum over i of x[r][i] * w[o][i], accumulated in FP32.
void matmul(Matmul how, const Half* x, const Half* w, float* y, int rows, int out, int in,
            cudaStream_t stream);

/// y[r] = table[tokens[r]].
void embed(const Half* table, const int* tokens, float* y, int rows, int width,
           cudaStream_t stream);

/// y[r] = x[from[r]] (x[r] if from is null), divided by its root mean square and
/// scaled by weight.
void rms_norm(const float* x, const int* from, const float* weight, float eps, Half* y, int rows,
              int width, cudaStream_t stream);

/// x += y, over count elements.
void add(float* x, const float* y, int count, cudaStream_t stream);

/// out = silu(gate) * up, over count elements: the two inputs of SwiGLU.
void silu_mul(const float* gate, const float* up, Half* out, int count, cudaStream_t stream);

/// Adds the bias to each query and applies rotary embeddings, in place. cos and
/// sin hold dim / 2 values per row.
void rotate_queries(float* q, const float* bias, const float* cos, const float* sin, int rows,
                    int heads, int dim, cudaStream_t stream);

/// Adds the bias, rotates if cos is not null, and stores heads * dim values of
/// each row at kv + slot[r] + head * head_stride.
void store(const float* x, const float* bias, const float* cos, const float* sin, Half* kv,
           const long long* slot, int rows, int heads, int dim, long long head_stride,
           cudaStream_t stream);

/// Where one row's keys and values are: its positions 0..length-1 lie in the
/// blocks blocks[first], blocks[first + 1], ...
struct RowSpan {
    int first;
    int length;
};

struct KvLayout {
    int block_tokens;
    int dim;
    long long block_elements;  // from one block to the next
    long long head_stride;     // from one head to the next within a block
};

/// scores[(r * heads + h) * max_length + t] = dot(q[r][h], key t) * scale.
/// keys points at the first block's keys of the layer.
void attention_scores(const float* q, const Half* keys, const int* blocks, const RowSpan* rows,
                      float* scores, int count, int heads, int heads_per_kv, int max_length,
                      float scale, KvLayout layout, cudaStream_t stream);

/// Softmax of every (row, head)'s scores, in place, then the weighted sum of its
/// values into out[r][h]. values points at the first block's values of the layer.
void attention_values(float* scores, const Half* values, const int* blocks, const RowSpan* rows,
                      Half* out, int count, int heads, int heads_per_kv, int max_length,
                      KvLayout layout, cudaStream_t stream);

/// Widens halves to FP32 (for tracing).
void widen(const Half* x, float* y, int count, cudaStream_t stream);

}  // namespace miniserve::cuda
