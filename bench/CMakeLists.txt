add_executable(miniserve-bench bench.cpp)
target_link_libraries(miniserve-bench PRIVATE miniserve miniserve_options)
