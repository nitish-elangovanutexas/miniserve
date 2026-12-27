cmake_minimum_required(VERSION 3.25)
project(miniserve VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MINISERVE_BUILD_TESTS "Build tests" ON)
option(MINISERVE_WERROR "Treat warnings as errors" ON)
option(MINISERVE_FUZZ "Build libFuzzer targets (clang only)" OFF)
option(MINISERVE_CUDA "Build the CUDA backend (needs nvcc)" OFF)
set(MINISERVE_SANITIZE "" CACHE STRING "Sanitizers, e.g. address,undefined or thread")

if(MINISERVE_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "Compute capabilities to compile for")
  enable_language(CUDA)
endif()

# The warnings are for the host compiler; nvcc does not take them.
add_library(miniserve_options INTERFACE)
target_compile_options(miniserve_options INTERFACE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion;-Wsign-conversion>"
  "$<$<COMPILE_LANGUAGE:CXX>:-Wold-style-cast;-Wnon-virtual-dtor;-Woverloaded-virtual>"
  "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MINISERVE_WERROR}>>:-Werror>")

if(MINISERVE_SANITIZE)
  target_compile_options(miniserve_options INTERFACE
    -fsanitize=${MINISERVE_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(miniserve_options INTERFACE -fsanitize=${MINISERVE_SANITIZE})
endif()

if(MINISERVE_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "MINISERVE_FUZZ needs clang")
  endif()
  target_compile_options(miniserve_options INTERFACE -fsanitize=fuzzer-no-link)
endif()

add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(bench)

if(MINISERVE_FUZZ)
  add_subdirectory(fuzz)
endif()

if(MINISERVE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
