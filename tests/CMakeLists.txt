include(FetchContent)

# Test-only dependencies, pinned by commit and content hash.
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/52eb8108c5bdec04579160ae17225d66034bd723.tar.gz
  URL_HASH SHA256=745c55415660044610f7fcd3af7a6420d5de16a7dbb9ebfe2e131275676232be
  DOWNLOAD_EXTRACT_TIMESTAMP ON
  SYSTEM)
FetchContent_Declare(rapidcheck
  URL https://github.com/emil-e/rapidcheck/archive/2c3c4365aca21ef4e612768fdc95b1ce8b39a651.tar.gz
  URL_HASH SHA256=d7c87d2a728b9cd7adec09aed44f34938cd1b0928b373f9b490c5b2f6d5ab9dc
  DOWNLOAD_EXTRACT_TIMESTAMP ON
  SYSTEM)
set(INSTALL_GTEST OFF)
set(BUILD_GMOCK OFF)
set(RC_ENABLE_GTEST ON)
FetchContent_MakeAvailable(googletest rapidcheck)
include(GoogleTest)

add_executable(property_tests
  property/kv_cache_property_test.cpp
  property/scheduler_property_test.cpp
  property/stop_matcher_property_test.cpp)
target_include_directories(property_tests PRIVATE support)
target_link_libraries(property_tests PRIVATE
  miniserve miniserve_options rapidcheck rapidcheck_gtest GTest::gtest_main)
gtest_discover_tests(property_tests PROPERTIES LABELS property)

add_library(miniserve_test_support STATIC support/test_model.cpp)
target_include_directories(miniserve_test_support PUBLIC support)
target_link_libraries(miniserve_test_support PUBLIC miniserve PRIVATE miniserve_options)

# Unicode's NFC conformance file, for the version the normalizer uses.
set(normalization_test ${CMAKE_CURRENT_BINARY_DIR}/NormalizationTest.txt)
file(DOWNLOAD https://www.unicode.org/Public/9.0.0/ucd/NormalizationTest.txt
  ${normalization_test}
  EXPECTED_HASH SHA256=2d48d848656b3cf889df59980ab13551988950c4ca8c5190a17c691a17f8b9bb)

add_executable(unit_tests
  unit/core_test.cpp
  unit/kernel_test.cpp
  unit/loader_test.cpp
  unit/model_test.cpp
  unit/quality_test.cpp
  unit/quant_kernel_test.cpp
  unit/quant_model_test.cpp
  unit/quant_test.cpp
  unit/scheduler_model_test.cpp
  unit/scheduler_test.cpp
  unit/server_test.cpp
  unit/server_protocol_test.cpp
  unit/speculative_test.cpp
  unit/thread_pool_test.cpp
  unit/tokenizer_test.cpp)
target_link_libraries(unit_tests PRIVATE
  miniserve miniserve_test_support miniserve_options GTest::gtest_main)
target_compile_definitions(unit_tests PRIVATE
  MINISERVE_NORMALIZATION_TEST="${normalization_test}"
  MINISERVE_TINY_TOKENIZER="${CMAKE_CURRENT_SOURCE_DIR}/data/tiny_tokenizer.json")
gtest_discover_tests(unit_tests PROPERTIES LABELS unit)

# Parity with Hugging Face. The fixtures come from tools/dump_reference.py; a
# missing fixture skips the test unless MINISERVE_REQUIRE_FIXTURES is set.
set(MINISERVE_FIXTURES ${PROJECT_SOURCE_DIR}/tests/data/generated)
set(model_root "$ENV{HOME}/models/miniserve")
if(DEFINED ENV{MINISERVE_MODEL_DIR})
  set(model_root "$ENV{MINISERVE_MODEL_DIR}")
endif()
set(MINISERVE_REAL_MODEL "${model_root}/qwen2.5-0.5b-instruct" CACHE PATH
  "Model directory for the tests that need real model files")

add_executable(model_parity_tests parity/model_parity_test.cpp)
target_link_libraries(model_parity_tests PRIVATE miniserve miniserve_options GTest::gtest_main)
target_include_directories(model_parity_tests PRIVATE support)
add_executable(sampler_parity_tests parity/sampler_parity_test.cpp)
target_link_libraries(sampler_parity_tests PRIVATE miniserve miniserve_options GTest::gtest_main)
target_include_directories(sampler_parity_tests PRIVATE support)

# Every kernel set is compared with the reference. MINISERVE_KERNELS selects one.
set(kernel_sets scalar)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND kernel_sets avx2)
endif()
foreach(kernels ${kernel_sets})
  foreach(name tiny tiny-untied)
    add_test(NAME parity.${name}.${kernels} COMMAND model_parity_tests)
    set_tests_properties(parity.${name}.${kernels} PROPERTIES
      ENVIRONMENT
        "MINISERVE_PARITY_MODEL=${MINISERVE_FIXTURES}/${name};MINISERVE_KERNELS=${kernels}"
      LABELS parity
      SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
  endforeach()
endforeach()

add_test(NAME parity.sampler COMMAND sampler_parity_tests)
set_tests_properties(parity.sampler PROPERTIES
  ENVIRONMENT MINISERVE_FIXTURES=${MINISERVE_FIXTURES}
  LABELS parity
  SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")

# The real 0.5B model: minutes with the scalar kernels, so only when asked for
# (ctest -C real -L real).
foreach(kernels ${kernel_sets})
  add_test(NAME parity.real.${kernels} CONFIGURATIONS real COMMAND model_parity_tests)
  set_tests_properties(parity.real.${kernels} PROPERTIES
    ENVIRONMENT "MINISERVE_PARITY_MODEL=${MINISERVE_REAL_MODEL};MINISERVE_KERNELS=${kernels}"
    LABELS real
    TIMEOUT 3600
    SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
endforeach()

# The committed reference cases need the real tokenizer.json.
add_executable(tokenizer_cases_tests parity/tokenizer_cases_test.cpp)
target_link_libraries(tokenizer_cases_tests PRIVATE miniserve miniserve_options GTest::gtest_main)
target_include_directories(tokenizer_cases_tests PRIVATE support)
target_compile_definitions(tokenizer_cases_tests PRIVATE
  MINISERVE_TOKENIZER_CASES="${CMAKE_CURRENT_SOURCE_DIR}/data/tokenizer_cases.json")
add_test(NAME parity.tokenizer_cases COMMAND tokenizer_cases_tests)
set_tests_properties(parity.tokenizer_cases PROPERTIES
  ENVIRONMENT MINISERVE_TOKENIZER_JSON=${MINISERVE_REAL_MODEL}/tokenizer.json
  LABELS parity
  SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")

# Run by hand (or CI) on the files from tools/tokenizer_corpus.py.
add_executable(tokenizer_parity parity/tokenizer_parity.cpp)
target_link_libraries(tokenizer_parity PRIVATE miniserve miniserve_options)

if(MINISERVE_CUDA)
  # Needs a GPU to run.
  add_executable(cuda_tests cuda/cuda_backend_test.cpp)
  target_link_libraries(cuda_tests PRIVATE
    miniserve_cuda miniserve_test_support miniserve_options GTest::gtest_main)
  gtest_discover_tests(cuda_tests PROPERTIES LABELS cuda DISCOVERY_MODE PRE_TEST)

  # Parity on the GPU, against references dumped on it.
  target_link_libraries(model_parity_tests PRIVATE miniserve_cuda)
  add_test(NAME parity.real.cuda CONFIGURATIONS real COMMAND model_parity_tests)
  set_tests_properties(parity.real.cuda PROPERTIES
    ENVIRONMENT "MINISERVE_PARITY_MODEL=${MINISERVE_REAL_MODEL};MINISERVE_PARITY_BACKEND=cuda"
    LABELS cuda
    TIMEOUT 3600)
endif()
