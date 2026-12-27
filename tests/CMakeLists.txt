include(FetchContent)

# Test-only dependencies, pinned by commit and content hash.
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/52eb8108c5bdec04579160ae17225d66034bd723.tar.gz
  URL_HASH SHA256=745c55415660044610f7fcd3af7a6420d5de16a7dbb9ebfe2e131275676232be
  DOWNLOAD_EXTRACT_TIMESTAMP ON
  SYSTEM)
set(INSTALL_GTEST OFF)
set(BUILD_GMOCK OFF)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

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
  unit/loader_test.cpp
  unit/model_test.cpp
  unit/tokenizer_test.cpp)
target_link_libraries(unit_tests PRIVATE
  miniserve miniserve_test_support miniserve_options GTest::gtest_main)
target_compile_definitions(unit_tests PRIVATE
  MINISERVE_NORMALIZATION_TEST="${normalization_test}"
  MINISERVE_TINY_TOKENIZER="${CMAKE_CURRENT_SOURCE_DIR}/data/tiny_tokenizer.json")
gtest_discover_tests(unit_tests PROPERTIES LABELS unit)
