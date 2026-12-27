#pragma once

#include <memory>

#include "miniserve/model/kernels.hpp"

namespace miniserve::avx2 {

/// An int8 or int4 matrix multiplied with AVX2, or with AVX-VNNI when `vnni`.
std::unique_ptr<Linear> make_quantized_linear(const QuantizedMatrix& matrix, ThreadPool* pool,
                                              bool vnni);

}  // namespace miniserve::avx2
