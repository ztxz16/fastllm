# Like the other media models, MAGI-2 can be built independently of the LLM core.
set_directory_properties(PROPERTIES COMPILE_OPTIONS "" COMPILE_DEFINITIONS "" INCLUDE_DIRECTORIES "")
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12)
    message(FATAL_ERROR "MAGI-2 requires Linux and CUDA 12 or later")
endif()
find_package(OpenMP QUIET COMPONENTS CXX)
# W1/W2 require BF16 tensor cores and cp.async. Do not drop the
# pre-Ampere architectures of unrelated model targets in a mixed build.
set(magi_archs ${FASTLLM_CUDA_ARCHITECTURES})
list(FILTER magi_archs EXCLUDE REGEX "^[0-7][0-9]([^0-9]|$)")
if(NOT magi_archs)
    message(FATAL_ERROR "MAGI-2 needs at least one CUDA architecture >= 80")
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set_target_properties(fastllm_continuous PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
if(FASTLLM_CUDA_COMPRESSION_OPTION)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:${FASTLLM_CUDA_COMPRESSION_OPTION}>)
endif()
add_library(fastllm_magi2 ${FASTLLM_MODEL_LIBRARY_TYPE}
    attention.cu video_blocks.cu checkpoint.cpp experts.cu stream.cpp host.cpp
    text.cu transformer.cu video.cu image.cu audio.cu media.cpp pipeline.cpp tokenizer.cpp)
target_include_directories(fastllm_magi2 PUBLIC ${PROJECT_SOURCE_DIR}/include/models/magi2
    PRIVATE ${PROJECT_SOURCE_DIR}/third_party/flashinfer ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(fastllm_magi2 PUBLIC fastllm_continuous PRIVATE OpenSSL::Crypto)
target_compile_options(fastllm_magi2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
set_target_properties(fastllm_magi2 PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17
    CUDA_ARCHITECTURES "${magi_archs}" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(OpenMP_CXX_FOUND AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND
   CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
    target_link_libraries(fastllm_magi2 PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(fastllm_magi2 PRIVATE MAGI_CPU_BF16)
    set_source_files_properties(host.cpp PROPERTIES COMPILE_OPTIONS
        "-mavx512f;-mavx512bf16;-mavx512vl;-mavx512bw;-mfma;-mprefer-vector-width=512;-fno-math-errno")
endif()
function(magi2_tool name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include/models/magi2
        ${PROJECT_SOURCE_DIR}/third_party/json11 ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    fastllm_link_model(${name} PRIVATE fastllm_magi2 cudart)
    set_target_properties(${name} PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17
        CUDA_ARCHITECTURES "${magi_archs}" BUILD_RPATH_USE_ORIGIN ON BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endfunction()
magi2_tool(magi2_generate main.cpp)
magi2_tool(magi2_server server.cpp)
target_include_directories(magi2_server PRIVATE ${PROJECT_SOURCE_DIR}/example/webui)
if(UNIT_TEST)
    enable_testing()
    target_compile_definitions(fastllm_magi2 PRIVATE MAGI_SELF_TESTS)
    magi2_tool(magi2_options ${PROJECT_SOURCE_DIR}/test/magi2/options.cpp)
    magi2_tool(magi2_kernels ${PROJECT_SOURCE_DIR}/test/magi2/check.cpp)
    magi2_tool(magi2_placement ${PROJECT_SOURCE_DIR}/test/magi2/placement.cu)
    target_compile_definitions(magi2_kernels PRIVATE MAGI_SELF_TESTS)
    target_compile_definitions(magi2_placement PRIVATE MAGI_SELF_TESTS)
    add_test(NAME magi2_options COMMAND magi2_options)
    add_test(NAME magi2_kernels COMMAND magi2_kernels)
    set_tests_properties(magi2_kernels PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 180)
endif()
