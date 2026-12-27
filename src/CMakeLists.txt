find_package(Threads REQUIRED)

add_library(miniserve STATIC
  core/json.cpp
  core/mapped_file.cpp
  core/utf8.cpp
  kernels/scalar/scalar_kernels.cpp
  loader/config.cpp
  loader/model_file.cpp
  loader/safetensors.cpp
  model/cpu_backend.cpp
  model/generate.cpp
  model/sampler.cpp
  tokenizer/split.cpp
  tokenizer/tokenizer.cpp
  tokenizer/unicode.cpp)
target_include_directories(miniserve PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(miniserve PRIVATE miniserve_options)
target_link_libraries(miniserve PUBLIC Threads::Threads)
