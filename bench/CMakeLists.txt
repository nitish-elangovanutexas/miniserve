add_executable(miniserve-bench bench.cpp)
target_link_libraries(miniserve-bench PRIVATE miniserve miniserve_options)

if(MINISERVE_CUDA)
  target_link_libraries(miniserve-bench PRIVATE miniserve_cuda)
  # Times the matrix kernels on their own, so it sees the device interface.
  add_executable(miniserve-cuda-bench cuda_bench.cpp)
  target_include_directories(miniserve-cuda-bench PRIVATE ${PROJECT_SOURCE_DIR}/src/cuda)
  target_link_libraries(miniserve-cuda-bench PRIVATE miniserve_cuda miniserve_options)
endif()
