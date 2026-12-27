foreach(name json safetensors config tokenizer_file encode http api)
  add_executable(fuzz_${name} fuzz_${name}.cpp)
  target_link_libraries(fuzz_${name} PRIVATE miniserve miniserve_options)
  target_link_options(fuzz_${name} PRIVATE -fsanitize=fuzzer)
endforeach()
target_compile_definitions(fuzz_encode PRIVATE
  MINISERVE_TINY_TOKENIZER="${PROJECT_SOURCE_DIR}/tests/data/tiny_tokenizer.json")
