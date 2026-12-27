add_library(miniserve STATIC
  core/json.cpp
  core/mapped_file.cpp
  core/utf8.cpp
  loader/config.cpp
  loader/model_file.cpp
  loader/safetensors.cpp
  model/sampler.cpp)
target_include_directories(miniserve PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(miniserve PRIVATE miniserve_options)
