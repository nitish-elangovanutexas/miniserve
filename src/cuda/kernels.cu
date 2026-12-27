// Device kernels, written for compute capability 7.5 (Tesla T4).
//
// Determinism: every output element is a sum taken in an order that depends only
// on the sizes of its own row, never on how many other rows are in the batch or
// where the row's blocks lie.
//
// Tensor core use follows the CUDA C++ Programming Guide, "Warp Matrix
// Functions": fragments of 16x16x16 halves accumulated in FP32, pointers aligned
// to 32 bytes and leading dimensions that are multiples of 16 bytes.

#include <cuda_fp16.h>
#include <mma.h>

#include "kernels.hpp"

namespace miniserve::cuda {
namespace {

namespace wmma = nvcuda::wmma;

__device__ inline float widen_half(Half bits) {
    return __half2float(*reinterpret_cast<__half*>(&bits));
}

__device__ inline Half narrow(float value) {
    const __half h = __float2half_rn(value);
    return *reinterpret_cast<const Half*>(&h);
}

int blocks_for(long long count, int threads) {
    return static_cast<int>((count + threads - 1) / threads);
}

// --- Matrix multiplication -------------------------------------------------

// One thread per output element.
__global__ void matmul_naive(const Half* __restrict__ x, const Half* __restrict__ w,
                             float* __restrict__ y, int rows, int out, int in) {
    const long long at = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= static_cast<long long>(rows) * out) {
        return;
    }
    const long long r = at / out;
    const long long o = at % out;
    float sum = 0.0F;
    for (int i = 0; i < in; ++i) {
        sum += widen_half(x[r * in + i]) * widen_half(w[o * in + i]);
    }
    y[at] = sum;
}

// One block per 16x16 tile of the output; the two operand tiles of each step are
// read once and shared.
__global__ void matmul_tiled(const Half* __restrict__ x, const Half* __restrict__ w,
                             float* __restrict__ y, int out, int in) {
    __shared__ float a[kTile][kTile];
    __shared__ float b[kTile][kTile];
    const long long r0 = static_cast<long long>(blockIdx.y) * kTile;
    const long long o0 = static_cast<long long>(blockIdx.x) * kTile;
    const int row = threadIdx.y;
    const int column = threadIdx.x;
    float sum = 0.0F;
    for (int i0 = 0; i0 < in; i0 += kTile) {
        a[row][column] = widen_half(x[(r0 + row) * in + i0 + column]);
        b[row][column] = widen_half(w[(o0 + row) * in + i0 + column]);
        __syncthreads();
        for (int i = 0; i < kTile; ++i) {
            sum += a[row][i] * b[column][i];
        }
        __syncthreads();
    }
    y[(r0 + row) * out + o0 + column] = sum;
}

// One warp per 16x16 tile of the output, on the tensor cores. x is matrix A, row
// major; w, stored outputs x inputs, is matrix B (inputs x outputs) by columns.
__global__ void matmul_tensor(const Half* __restrict__ x, const Half* __restrict__ w,
                              float* __restrict__ y, int rows, int out, int in) {
    constexpr int kWarp = 32;
    const long long tile =
        static_cast<long long>(blockIdx.x) * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int columns = out / kTile;
    if (tile >= static_cast<long long>(rows / kTile) * columns) {
        return;  // the same for the whole warp
    }
    const long long r0 = tile / columns * kTile;
    const long long o0 = tile % columns * kTile;

    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> c;
    wmma::fill_fragment(c, 0.0F);
    const __half* left = reinterpret_cast<const __half*>(x) + r0 * in;
    const __half* right = reinterpret_cast<const __half*>(w) + o0 * in;
    for (int i = 0; i < in; i += kTile) {
        wmma::load_matrix_sync(a, left + i, in);
        wmma::load_matrix_sync(b, right + i, in);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(y + r0 * out + o0, c, out, wmma::mem_row_major);
}

// --- Per-row and elementwise kernels ---------------------------------------

__global__ void embed_rows(const Half* __restrict__ table, const int* __restrict__ tokens,
                           float* __restrict__ y, int width) {
    const long long r = blockIdx.x;
    const long long token = tokens[r];
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        y[r * width + i] = widen_half(table[token * width + i]);
    }
}

// Sums values[0..threads) in a fixed tree; every thread of the block calls it.
__device__ float block_sum(float* values, float own, int threads) {
    values[threadIdx.x] = own;
    __syncthreads();
    for (int step = 1; step < threads; step *= 2) {
        if (threadIdx.x % (2 * step) == 0 && threadIdx.x + step < threads) {
            values[threadIdx.x] += values[threadIdx.x + step];
        }
        __syncthreads();
    }
    return values[0];
}

__global__ void rms_norm_rows(const float* __restrict__ x, const int* __restrict__ from,
                              const float* __restrict__ weight, float eps, Half* __restrict__ y,
                              int width) {
    __shared__ float partial[kBlockThreads];
    const long long r = blockIdx.x;
    const long long source = from == nullptr ? r : from[r];
    const float* row = x + source * width;
    float squares = 0.0F;
    for (int i = threadIdx.x; i < width; i += kBlockThreads) {
        squares += row[i] * row[i];
    }
    const float total = block_sum(partial, squares, kBlockThreads);
    const float scale = rsqrtf(total / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += kBlockThreads) {
        y[r * width + i] = narrow(row[i] * scale * weight[i]);
    }
}

__global__ void add_elements(float* __restrict__ x, const float* __restrict__ y, int count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        x[i] += y[i];
    }
}

__global__ void silu_mul_elements(const float* __restrict__ gate, const float* __restrict__ up,
                                  Half* __restrict__ out, int count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = narrow(gate[i] / (1.0F + expf(-gate[i])) * up[i]);
    }
}

__global__ void widen_elements(const Half* __restrict__ x, float* __restrict__ y, int count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        y[i] = widen_half(x[i]);
    }
}

// Element i of a vector with rotary embeddings applied (the rotate-half layout).
__device__ inline float rotated(const float* x, const float* bias, const float* cos,
                                const float* sin, int i, int half) {
    if (cos == nullptr) {
        return x[i] + bias[i];
    }
    if (i < half) {
        return (x[i] + bias[i]) * cos[i] - (x[i + half] + bias[i + half]) * sin[i];
    }
    return (x[i] + bias[i]) * cos[i - half] + (x[i - half] + bias[i - half]) * sin[i - half];
}

// One block per (row, head). The rotated values are computed into shared memory
// first, since each depends on two elements of q that are overwritten.
__global__ void rotate_query_rows(float* __restrict__ q, const float* __restrict__ bias,
                                  const float* __restrict__ cos, const float* __restrict__ sin,
                                  int heads, int dim) {
    extern __shared__ float out[];
    const long long r = blockIdx.x / heads;
    const int h = blockIdx.x % heads;
    const int half = dim / 2;
    float* row = q + (r * heads + h) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out[i] = rotated(row, bias + h * dim, cos + r * half, sin + r * half, i, half);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        row[i] = out[i];
    }
}

__global__ void store_rows(const float* __restrict__ x, const float* __restrict__ bias,
                           const float* __restrict__ cos, const float* __restrict__ sin,
                           Half* __restrict__ kv, const long long* __restrict__ slot, int heads,
                           int dim, long long head_stride) {
    const long long r = blockIdx.x / heads;
    const int h = blockIdx.x % heads;
    const int half = dim / 2;
    const float* row = x + (r * heads + h) * dim;
    Half* to = kv + slot[r] + h * head_stride;
    const float* row_cos = cos == nullptr ? nullptr : cos + r * half;
    const float* row_sin = sin == nullptr ? nullptr : sin + r * half;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        to[i] = narrow(rotated(row, bias + h * dim, row_cos, row_sin, i, half));
    }
}

// --- Attention -------------------------------------------------------------

__device__ inline const Half* position(const Half* base, const int* blocks, RowSpan row, int t,
                                       int kv_head, KvLayout layout) {
    const long long block = blocks[row.first + t / layout.block_tokens];
    return base + block * layout.block_elements + kv_head * layout.head_stride +
           static_cast<long long>(t % layout.block_tokens) * layout.dim;
}

__global__ void score_rows(const float* __restrict__ q, const Half* __restrict__ keys,
                           const int* __restrict__ blocks, const RowSpan* __restrict__ rows,
                           float* __restrict__ scores, int heads, int heads_per_kv, int max_length,
                           float scale, KvLayout layout) {
    const int task = blockIdx.x;
    const int r = task / heads;
    const int h = task % heads;
    const RowSpan row = rows[r];
    const float* query = q + static_cast<long long>(task) * layout.dim;
    float* out = scores + static_cast<long long>(task) * max_length;
    for (int t = threadIdx.x; t < row.length; t += blockDim.x) {
        const Half* key = position(keys, blocks, row, t, h / heads_per_kv, layout);
        float sum = 0.0F;
        for (int i = 0; i < layout.dim; ++i) {
            sum += query[i] * widen_half(key[i]);
        }
        out[t] = sum * scale;
    }
}

// One block per (row, head), one thread per dimension of the head.
__global__ void attend_rows(float* __restrict__ scores, const Half* __restrict__ values,
                            const int* __restrict__ blocks, const RowSpan* __restrict__ rows,
                            Half* __restrict__ out, int heads, int heads_per_kv, int max_length,
                            KvLayout layout) {
    extern __shared__ float partial[];
    const int task = blockIdx.x;
    const int r = task / heads;
    const int h = task % heads;
    const int threads = blockDim.x;
    const RowSpan row = rows[r];
    float* score = scores + static_cast<long long>(task) * max_length;

    float largest = -INFINITY;
    for (int t = threadIdx.x; t < row.length; t += threads) {
        largest = fmaxf(largest, score[t]);
    }
    partial[threadIdx.x] = largest;
    __syncthreads();
    for (int step = 1; step < threads; step *= 2) {
        if (threadIdx.x % (2 * step) == 0 && threadIdx.x + step < threads) {
            partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + step]);
        }
        __syncthreads();
    }
    largest = partial[0];
    __syncthreads();

    float sum = 0.0F;
    for (int t = threadIdx.x; t < row.length; t += threads) {
        score[t] = expf(score[t] - largest);
        sum += score[t];
    }
    const float total = block_sum(partial, sum, threads);

    const int d = threadIdx.x;
    if (d >= layout.dim) {
        return;
    }
    float weighted = 0.0F;
    for (int t = 0; t < row.length; ++t) {
        const Half* value = position(values, blocks, row, t, h / heads_per_kv, layout);
        weighted += score[t] * widen_half(value[d]);
    }
    out[static_cast<long long>(task) * layout.dim + d] = narrow(weighted / total);
}

// A head's threads: at least one per dimension, and a power of two for the tree.
int head_threads(int dim) {
    int threads = 32;
    while (threads < dim) {
        threads *= 2;
    }
    return threads;
}

}  // namespace

void matmul(Matmul how, const Half* x, const Half* w, float* y, int rows, int out, int in,
            cudaStream_t stream) {
    const long long elements = static_cast<long long>(rows) * out;
    switch (how) {
        case Matmul::kNaive:
            matmul_naive<<<blocks_for(elements, kBlockThreads), kBlockThreads, 0, stream>>>(
                x, w, y, rows, out, in);
            break;
        case Matmul::kTiled:
            matmul_tiled<<<dim3(out / kTile, rows / kTile), dim3(kTile, kTile), 0, stream>>>(
                x, w, y, out, in);
            break;
        case Matmul::kTensor: {
            constexpr int kWarps = 8;
            const long long tiles = elements / (kTile * kTile);
            matmul_tensor<<<blocks_for(tiles, kWarps), kWarps * 32, 0, stream>>>(x, w, y, rows, out,
                                                                                 in);
            break;
        }
    }
}

void embed(const Half* table, const int* tokens, float* y, int rows, int width,
           cudaStream_t stream) {
    embed_rows<<<rows, kBlockThreads, 0, stream>>>(table, tokens, y, width);
}

void rms_norm(const float* x, const int* from, const float* weight, float eps, Half* y, int rows,
              int width, cudaStream_t stream) {
    rms_norm_rows<<<rows, kBlockThreads, 0, stream>>>(x, from, weight, eps, y, width);
}

void add(float* x, const float* y, int count, cudaStream_t stream) {
    add_elements<<<blocks_for(count, kBlockThreads), kBlockThreads, 0, stream>>>(x, y, count);
}

void silu_mul(const float* gate, const float* up, Half* out, int count, cudaStream_t stream) {
    silu_mul_elements<<<blocks_for(count, kBlockThreads), kBlockThreads, 0, stream>>>(gate, up, out,
                                                                                      count);
}

void widen(const Half* x, float* y, int count, cudaStream_t stream) {
    widen_elements<<<blocks_for(count, kBlockThreads), kBlockThreads, 0, stream>>>(x, y, count);
}

void rotate_queries(float* q, const float* bias, const float* cos, const float* sin, int rows,
                    int heads, int dim, cudaStream_t stream) {
    rotate_query_rows<<<rows * heads, head_threads(dim), dim * sizeof(float), stream>>>(
        q, bias, cos, sin, heads, dim);
}

void store(const float* x, const float* bias, const float* cos, const float* sin, Half* kv,
           const long long* slot, int rows, int heads, int dim, long long head_stride,
           cudaStream_t stream) {
    store_rows<<<rows * heads, head_threads(dim), 0, stream>>>(x, bias, cos, sin, kv, slot, heads,
                                                               dim, head_stride);
}

void attention_scores(const float* q, const Half* keys, const int* blocks, const RowSpan* rows,
                      float* scores, int count, int heads, int heads_per_kv, int max_length,
                      float scale, KvLayout layout, cudaStream_t stream) {
    constexpr int kThreads = 128;
    score_rows<<<count * heads, kThreads, 0, stream>>>(q, keys, blocks, rows, scores, heads,
                                                       heads_per_kv, max_length, scale, layout);
}

void attention_values(float* scores, const Half* values, const int* blocks, const RowSpan* rows,
                      Half* out, int count, int heads, int heads_per_kv, int max_length,
                      KvLayout layout, cudaStream_t stream) {
    const int threads = head_threads(layout.dim);
    attend_rows<<<count * heads, threads, threads * sizeof(float), stream>>>(
        scores, values, blocks, rows, out, heads, heads_per_kv, max_length, layout);
}

}  // namespace miniserve::cuda
