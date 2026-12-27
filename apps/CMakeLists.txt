add_executable(miniserve-cli miniserve_cli.cpp)
target_link_libraries(miniserve-cli PRIVATE miniserve miniserve_options)

add_executable(miniserve-quantize miniserve_quantize.cpp)
target_link_libraries(miniserve-quantize PRIVATE miniserve miniserve_options)

add_executable(miniserve-eval miniserve_eval.cpp)
target_link_libraries(miniserve-eval PRIVATE miniserve miniserve_options)

add_executable(miniserve-server miniserve_server.cpp)
target_link_libraries(miniserve-server PRIVATE miniserve miniserve_options)

if(MINISERVE_CUDA)
  target_link_libraries(miniserve-cli PRIVATE miniserve_cuda)
  target_link_libraries(miniserve-server PRIVATE miniserve_cuda)
endif()
