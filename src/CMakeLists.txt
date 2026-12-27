find_package(Threads REQUIRED)

add_library(miniserve STATIC
  core/json.cpp
  core/mapped_file.cpp
  core/utf8.cpp
  kernels/dispatch.cpp
  kernels/scalar/scalar_kernels.cpp
  kvcache/kv_cache.cpp
  loader/config.cpp
  loader/model_file.cpp
  loader/safetensors.cpp
  loader/safetensors_writer.cpp
  model/batch.cpp
  model/cpu_backend.cpp
  model/generate.cpp
  model/sampler.cpp
  quant/quality.cpp
  quant/quantize.cpp
  quant/quantize_model.cpp
  runtime/thread_pool.cpp
  sched/scheduler.cpp
  server/api.cpp
  server/engine.cpp
  server/http.cpp
  server/metrics.cpp
  server/server.cpp
  server/stop_matcher.cpp
  spec/speculative.cpp
  tokenizer/split.cpp
  tokenizer/tokenizer.cpp
  tokenizer/unicode.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  target_sources(miniserve PRIVATE kernels/avx2/avx2_kernels.cpp
    kernels/avx2/quant_kernels.cpp)
endif()
target_include_directories(miniserve PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(miniserve PRIVATE miniserve_options)
target_link_libraries(miniserve PUBLIC Threads::Threads)

if(MINISERVE_CUDA)
  # Its own library, so that nothing else needs the CUDA toolkit.
  find_package(CUDAToolkit REQUIRED)
  add_library(miniserve_cuda STATIC cuda/cuda_backend.cpp cuda/kernels.cu)
  set_target_properties(miniserve_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(miniserve_cuda
    PUBLIC miniserve CUDA::cudart PRIVATE miniserve_options)
  target_compile_definitions(miniserve_cuda INTERFACE MINISERVE_HAS_CUDA)
endif()
