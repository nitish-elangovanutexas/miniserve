add_executable(miniserve-cli miniserve_cli.cpp)
target_link_libraries(miniserve-cli PRIVATE miniserve miniserve_options)
