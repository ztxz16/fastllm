cmake_minimum_required(VERSION 3.5)

option(BUILD_NATIVE_SERVER "Build the native HTTP inference server" OFF)
if(BUILD_NATIVE_SERVER)
    if(CMAKE_VERSION VERSION_LESS 3.24)
        message(FATAL_ERROR "The source-built native server requires CMake 3.24 or newer")
    endif()
    include(server/deps/bootstrap.cmake)
elseif(VCPKG_MANIFEST_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/server/deps")
    # Reusing a build tree after disabling the server should not reinstall its packages.
    set(VCPKG_MANIFEST_INSTALL OFF)
endif()

project(fastllm LANGUAGES CXX)

option(USE_NUMAS "use numas" ON)

option(USE_CUDA "use CUDA" OFF)
option(FASTLLM_LLM_CUDA_PTX "Include PTX fallback in LLM CUDA targets" ON)
option(CUDA_NO_TENSOR_CORE "Optimize for legacy CUDA GPUs which has Tensor Core." OFF)
option(CUDA_MEM_DEBUG "Enable CUDA memory pool debug logging" OFF)

option(USE_ROCM "use ROCm" OFF)

option(USE_TFACC "use tfacc" OFF)

option(PY_API "python api" OFF)

option(USE_MMAP "use mmap" OFF)

option(USE_SENTENCEPIECE "use sentencepiece" OFF)

option(USE_IVCOREX "use iluvatar corex gpu" OFF)

option(BUILD_CLI "build cli" OFF)

option(UNIT_TEST "build unit tests" OFF)
option(FASTLLM_P0_CPU_REGRESSIONS "Build P0 production-helper CPU regressions" OFF)

option(BUILD_HY_NOMAS "build the native HY-Nomas continuous-tensor backend" OFF)
option(BUILD_QWEN_IMAGE "build native Qwen-Image-2.1" OFF)
option(BUILD_LINGBOT_WORLD "build native LingBot-World 2.0" OFF)
option(BUILD_MINIMAX_H3 "build native MiniMax-H3" OFF)
option(BUILD_DUO "build native Duo streaming realization backend" OFF)
option(FASTLLM_MERGE_MEDIA "Link all media inference backends into the Linux CUDA wheel core" OFF)
if(FASTLLM_MERGE_MEDIA)
    if(NOT (MAKE_WHL_X86 AND USE_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux"))
        message(FATAL_ERROR "FASTLLM_MERGE_MEDIA requires a Linux x86 CUDA wheel build")
    endif()
    set(BUILD_DUO ON)
    set(BUILD_HY_NOMAS ON)
    set(BUILD_QWEN_IMAGE ON)
    set(BUILD_LINGBOT_WORLD ON)
endif()
if(BUILD_DUO)
    set(BUILD_MINIMAX_H3 ON)
endif()

if((BUILD_HY_NOMAS OR BUILD_QWEN_IMAGE OR BUILD_LINGBOT_WORLD OR BUILD_MINIMAX_H3) AND NOT USE_CUDA)
    message(FATAL_ERROR "Continuous-tensor models require USE_CUDA=ON")
endif()

if(NOT DEFINED CUDA_ARCH)
    if(DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CUDA_ARCH "native")
    endif()
endif()

# ROCm device detection function
function(detect_rocm_devices)
    if(USE_ROCM)
        # Try to find rocminfo
        find_program(ROCMINFO rocminfo PATHS ${ROCM_PATH}/bin /opt/rocm/bin)
        
        if(ROCMINFO)
            # Execute rocminfo to get device info
            execute_process(
                COMMAND ${ROCMINFO}
                OUTPUT_VARIABLE ROCMINFO_OUTPUT
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            
            # Parse the output to find device architectures
            set(DETECTED_ARCHS "")
            set(HAS_MI50 FALSE)
            
            # Extract gfx architectures from rocminfo output
            string(REGEX MATCHALL "Name:[ \t]+gfx[0-9a-f]+" GFX_MATCHES "${ROCMINFO_OUTPUT}")
            foreach(MATCH ${GFX_MATCHES})
                string(REGEX REPLACE "Name:[ \t]+" "" ARCH ${MATCH})
                list(APPEND DETECTED_ARCHS ${ARCH})
                if(${ARCH} STREQUAL "gfx906")
                    set(HAS_MI50 TRUE)
                endif()
            endforeach()
            
            # Also check for device names containing MI50
            string(REGEX MATCH "Marketing Name:[ \t]+[^\n]*MI50" MI50_MATCH "${ROCMINFO_OUTPUT}")
            if(MI50_MATCH)
                set(HAS_MI50 TRUE)
            endif()
            
            # Remove duplicates
            if(DETECTED_ARCHS)
                list(REMOVE_DUPLICATES DETECTED_ARCHS)
            endif()
            
            # Set parent scope variables
            set(ROCM_DETECTED_ARCHS "${DETECTED_ARCHS}" PARENT_SCOPE)
            set(ROCM_HAS_MI50 ${HAS_MI50} PARENT_SCOPE)
        else()
            message(WARNING "rocminfo not found, cannot auto-detect ROCm devices")
            set(ROCM_DETECTED_ARCHS "" PARENT_SCOPE)
            set(ROCM_HAS_MI50 FALSE PARENT_SCOPE)
        endif()
    endif()
endfunction()

# Call device detection
detect_rocm_devices()

# Set ROCM_ARCH based on detection or use default
if(USE_ROCM)
    if(NOT DEFINED ROCM_ARCH)
        if(ROCM_DETECTED_ARCHS)
            # Use detected architectures
            set(ROCM_ARCH "${ROCM_DETECTED_ARCHS}")
            message(STATUS "Auto-detected ROCm architectures: ${ROCM_ARCH}")
        else()
            # Use default if detection failed
            set(ROCM_ARCH "gfx908;gfx90a;gfx1100")
            message(STATUS "ROCM_ARCH not set and auto-detection failed, using default: ${ROCM_ARCH}")
        endif()
    else()
        message(STATUS "Using user-specified ROCM_ARCH: ${ROCM_ARCH}")
        # Check if user specified gfx906
        if("gfx906" IN_LIST ROCM_ARCH)
            set(ROCM_HAS_MI50 TRUE)
            message(STATUS "gfx906 (MI50) found in user-specified ROCM_ARCH")
        endif()
    endif()
    
    # Report MI50 detection status
    if(ROCM_HAS_MI50)
        message(STATUS "MI50 device detected (gfx906)")
    endif()
endif()

message(STATUS "USE_NUMAS: ${USE_NUMAS}")

message(STATUS "USE_CUDA: ${USE_CUDA}")

message(STATUS "USE_ROCM: ${USE_ROCM}")

message(STATUS "CUDA_ARCH: ${CUDA_ARCH}")

message(STATUS "USE_TFACC: ${USE_TFACC}")

message(STATUS "For legacy CUDA GPUs: ${CUDA_NO_TENSOR_CORE}")

message(STATUS "CUDA_MEM_DEBUG: ${CUDA_MEM_DEBUG}")

message(STATUS "PYTHON_API: ${PY_API}")

message(STATUS "BUILD_CLI: ${BUILD_CLI}")

message(STATUS "USE_SENTENCEPIECE: ${USE_SENTENCEPIECE}")

message(STATUS "USE_IVCOREX: ${USE_IVCOREX}")

message(STATUS "MAKE_WHL_X86: ${MAKE_WHL_X86}")

set(CMAKE_BUILD_TYPE "Release")

string(REGEX REPLACE "^([0-9]+)\\.[0-9]+\\.[0-9]+$" "\\1" CXX_MAJOR_VERSION "${CMAKE_CXX_COMPILER_VERSION}")

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    string(REPLACE "/Ob2" "/Ob1 /Gy" CMAKE_CXX_FLAGS_RELEASE ${CMAKE_CXX_FLAGS_RELEASE})
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DNOMINMAX /std:c++17 /arch:AVX2 /source-charset:utf-8")
    if (CXX_MAJOR_VERSION GREATER_EQUAL 19 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set_source_files_properties(
            "src/devices/cpu/avx512f.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512bf16.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512vnni.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
    endif()
else()
    if (MAKE_WHL_X86)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2 -mavx -mavx2 -mf16c -mfma -static-libstdc++ -static-libgcc -fPIC -Wl,-Bsymbolic -Wl,--exclude-libs,ALL")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2 -march=native")
    endif()
    message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
    if (CXX_MAJOR_VERSION GREATER_EQUAL 10 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set_source_files_properties(
            "src/devices/cpu/avx512f.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl"
        )
        
        set_source_files_properties(
            "src/devices/cpu/avx512bf16.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512vnni.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512vnni;-mavx512f"
        )
        set(AMX_COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl")
        if (CXX_MAJOR_VERSION GREATER_EQUAL 11)
            list(APPEND AMX_COMPILE_OPTIONS "-mamx-tile" "-mamx-bf16")
            message(STATUS "AMX support enabled (g++ >= 11)")
        endif()
        set_source_files_properties(
            "src/devices/cpu/amx.cpp"
            PROPERTIES
            COMPILE_OPTIONS "${AMX_COMPILE_OPTIONS}"
        )
    endif()
endif()


# ---- SSD 前缀缓存依赖（移植自源仓库；OpenSSL + SQLite3 都存在才启用）----
find_package(OpenSSL QUIET)
find_package(SQLite3 QUIET HINTS "$ENV{CONDA_PREFIX}")
if (NOT SQLite3_FOUND)
    find_path(SQLite3_INCLUDE_DIR sqlite3.h HINTS "$ENV{CONDA_PREFIX}/include")
    find_library(SQLite3_LIBRARY sqlite3 HINTS "$ENV{CONDA_PREFIX}/lib")
    find_package(SQLite3 QUIET)
endif()
if (OpenSSL_FOUND AND SQLite3_FOUND)
    message(STATUS "SSD prefix cache: OpenSSL + SQLite3 found -> disk_prefix_cache enabled")
    add_compile_definitions(FASTLLM_DISK_PREFIX_CACHE)
    list(APPEND FASTLLM_LINKED_LIBS OpenSSL::Crypto SQLite::SQLite3)
else()
    message(STATUS "SSD prefix cache: OpenSSL or SQLite3 missing -> disk_prefix_cache disabled")
endif()

if(FASTLLM_MERGE_MEDIA)
    # Retain the wheel's static C++ ABI and a shared exception unwinder even
    # for the C++20 live worker. The build host has newer GLIBCXX symbols.
    string(REPLACE "-static-libstdc++" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    # The native ASR target also enables C. Its implicit link directories can
    # precede the C++ driver's defaults when the system gcc has a different version.
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libstdc++.a
        OUTPUT_VARIABLE cxx_runtime OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(cxx_runtime_dir "${cxx_runtime}" DIRECTORY)
    add_link_options($<$<LINK_LANGUAGE:CXX>:-L${cxx_runtime_dir}> $<$<LINK_LANGUAGE:CXX>:-static-libstdc++>)
    string(REPLACE "-static-libgcc" "-shared-libgcc" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE "--exclude-libs,ALL" "--exclude-libs,libstdc++.a:libgcc.a:libgcc_eh.a"
        CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(FASTLLM_MODEL_LIBRARY_TYPE STATIC)
else()
    set(FASTLLM_MODEL_LIBRARY_TYPE SHARED)
endif()

# Tools, servers and test bridges consume the same runtime as the installed wheel.
function(fastllm_link_model target access model)
    if(FASTLLM_MERGE_MEDIA)
        target_link_libraries(${target} ${access} fastllm_tools ${ARGN})
    else()
        target_link_libraries(${target} ${access} ${model} ${ARGN})
    endif()
endfunction()

message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
file(GLOB GRAPH_MODEL_FILES "src/models/graph/*.cpp")
file(GLOB BLOCK_FILES "src/blocks/*.cpp")
file(GLOB CPU_DEVICE_FILES "src/devices/cpu/*.cpp")
# Large model units should start alongside CUDA templates rather than after
# all CUDA jobs have been queued. Keep them out of FASTLLM_CXX_SOURCES below.
set(FASTLLM_LARGE_MODEL_SOURCES src/models/qwen3_5.cpp)
set(FASTLLM_CXX_SOURCES src/exl3.cpp src/fastllm.cpp src/pd.cpp src/models/naive_n05_pd.cpp src/device.cpp src/model.cpp src/contextconfig.cpp src/executor.cpp src/template.cpp src/graph.cpp src/tokenizer.cpp
        src/devices/disk/diskdevice.cpp src/utils/autotune.cpp src/utils/kernel_registry.cpp
        src/models/graphllm.cpp src/models/chatglm.cpp src/models/moss.cpp src/models/llama.cpp src/models/qwen.cpp src/models/basellm.cpp src/kvmem.cpp src/models/basellmkvmem.cpp
        src/models/glm.cpp src/models/minicpm.cpp src/models/minicpm3.cpp src/models/internlm2.cpp src/models/bert.cpp src/models/moe.cpp src/models/deepseekv2.cpp src/models/deepseekv4.cpp
        src/models/deepseekv41.cpp src/models/deepseekv41_execution.cpp src/models/deepseekv41_gpu.cpp src/models/deepseekv41_hybrid.cpp src/models/deepseekv41_vision.cpp src/models/deepseekv41_dspark.cpp src/models/dots3_note.cpp
        src/models/phi3.cpp src/models/xlmroberta.cpp src/models/cogvlm.cpp src/models/qwen3.cpp src/models/sensenova_loop.cpp src/models/inkling2/model.cpp src/models/inkling2/gguf.cpp src/models/qwen3_moe.cpp src/models/hy_v3.cpp src/models/hy4_flash.cpp src/models/hy4_flash_gpu.cpp src/models/hy4_flash_hybrid.cpp src/models/hy4_flash_kv.cpp src/models/hy4_flash_gguf.cpp src/models/qwen3_next.cpp
        src/models/qwen4_exp.cpp src/models/qwen4_exp_gdn.cpp src/models/qwen4_exp_qsa.cpp
        src/models/qwen4_exp_hc.cpp src/models/qwen4_exp_moe.cpp src/models/qwen4_exp_gpu.cpp
        src/models/qwen4_exp_graph.cpp src/models/qwen4_exp_gpu_graph.cpp src/models/qwen4_exp_hybrid_graph.cpp
        src/models/qwen4_exp_hybrid.cpp src/models/qwen4_exp_hybrid_parallel.cpp src/models/qwen4_exp_tp.cpp
        src/models/qwen4_exp_pp.cpp
        src/utils/hybrid_moe.cpp src/utils/host_nvfp4.cpp src/utils/hybrid_parallel.cpp src/models/kimi_k3.cpp src/models/naive_n05_flash.cpp src/models/naive_n05_tp.cpp src/models/naive_n05_history.cpp src/models/naive_n05_draft.cpp src/models/naive_n05_draft_pipeline.cpp src/models/naive_n05_kvmem.cpp
        src/devices/multicuda/fastllm-naive-draft-execution.cpp
        src/models/minimax.cpp src/models/hunyuan.cpp
        src/models/ernie4_5.cpp
        src/models/ernie55/model.cpp
        src/models/pangu_moe.cpp src/models/glm4_moe.cpp src/models/glm5_moe_dsa.cpp src/models/glm5_next.cpp src/models/glm5_next_gpu.cpp src/models/glm5_next_hybrid.cpp src/models/gpt_oss.cpp
        src/models/clover.cpp src/models/clover_parallel.cpp src/models/clover_sampling.cpp src/models/clover_generation.cpp src/models/minimax_m2.cpp src/models/qwen2.cpp src/models/gemma4.cpp src/models/step3p5.cpp src/models/laguna.cpp
        third_party/json11/json11.cpp
        third_party/gguf/gguf.cpp third_party/gguf/ggml-quant.cpp third_party/gguf/ggml-iqk.cpp third_party/gguf/ggml-dequantize.cpp
        third_party/gguf/gguf-adapter.cpp third_party/gguf/basalt.cpp
        ${CPU_DEVICE_FILES}
        ${BLOCK_FILES}
        ${GRAPH_MODEL_FILES})

if (OpenSSL_FOUND AND SQLite3_FOUND AND UNIX AND NOT APPLE)
    list(APPEND FASTLLM_CXX_SOURCES src/utils/disk_prefix_cache.cpp)
    # SSD prefix cache V5 (DESIGN-V5-draft3), default store; FASTLLM_PREFIX_V5=0 selects V4.
    list(APPEND FASTLLM_CXX_SOURCES src/utils/disk_prefix_v5.cpp)
    # v4-only storage configuration and capability negotiation.
    list(APPEND FASTLLM_CXX_SOURCES src/utils/disk_prefix_storage_config.cpp)
    # v4 记录/对象表/manifest 节点编解码（SSD_CACHE_REWRITE_PLAN.md §10.1/§10.2）
    list(APPEND FASTLLM_CXX_SOURCES src/utils/disk_prefix_format_v4.cpp)
    # 写盘协调器：非阻塞准入、固定哈希池、按序消费、预算/生命周期（§6/§7）
    list(APPEND FASTLLM_CXX_SOURCES src/utils/disk_prefix_write_coordinator.cpp)
endif()

include_directories(include)
include_directories(include/utils)
include_directories(include/models)
include_directories(include/blocks)
include_directories(include/devices/cpu)
include_directories(include/devices/disk)
include_directories(third_party/json11)
include_directories(third_party/gguf)
include_directories(third_party/flashinfer)

if (USE_MMAP)
    add_compile_definitions(USE_MMAP)
endif()

if (USE_SENTENCEPIECE)
    set(CMAKE_CXX_STANDARD 17)
    add_compile_definitions(USE_SENTENCEPIECE)
    set(FASTLLM_LINKED_LIBS ${FASTLLM_LINKED_LIBS} sentencepiece)
endif()

if (USE_CUDA AND NOT USE_ROCM)
    set_property(SOURCE src/models/ernie55/model.cpp APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ERNIE55_CUDA)
    list(APPEND FASTLLM_CXX_SOURCES
        src/models/ernie55/decoder.cpp src/models/ernie55/dspark.cpp src/models/ernie55/admission.cpp
        src/models/ernie55/prefix.cpp src/models/ernie55/graph.cpp src/models/ernie55/batch.cpp
        src/devices/cuda/ernie55/weights.cpp src/devices/cuda/ernie55/attention.cpp
        src/devices/cuda/ernie55/hca.cpp src/devices/cuda/ernie55/dsa.cpp
        src/devices/cuda/ernie55/mhc.cpp src/devices/cuda/ernie55/moe.cpp
        src/devices/cuda/ernie55/cache.cpp src/devices/cuda/ernie55/prefix-cache.cpp src/devices/cuda/ernie55/head.cpp)
endif()

if (USE_CUDA)
    enable_language(CUDA)
    if (CMAKE_BUILD_TYPE STREQUAL "Release" AND CMAKE_CUDA_FLAGS_RELEASE STREQUAL "")
        set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "CUDA release flags" FORCE)
    endif()
    if ("cuda_std_20" IN_LIST CMAKE_CUDA_COMPILE_FEATURES)
        set(CMAKE_CUDA_STANDARD 20)
    else()
        set(CMAKE_CUDA_STANDARD 17)
        message(STATUS "CUDA20 is unavailable for this CMake/NVCC combination, falling back to CUDA17")
    endif()
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # NVCC 12.8-13.0 ICEs in std::_Destroy for these C++20 host containers.
    # They require only C++17; retain C++20 for the other CUDA/DeepGEMM units.
    if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8 AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.1)
        set_source_files_properties(
            src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
            test/basic/test_cuda_gguf_moe_cache.cu
            PROPERTIES COMPILE_OPTIONS "-std=c++17")
    endif()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
    # TurboMind s884 内核（third_party/turbomind）依赖这些 nvcc 特性。
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
    if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        # Preserve legacy compression for normal builds; wheel releases opt in
        # to CUDA 12.4+ compression. Compression itself retains all images.
        set(FASTLLM_CUDA_COMPRESSION "legacy" CACHE STRING "CUDA fatbinary compression mode")
        set_property(CACHE FASTLLM_CUDA_COMPRESSION PROPERTY STRINGS legacy size speed balance default none)
        if (FASTLLM_CUDA_COMPRESSION STREQUAL "legacy")
            set(FASTLLM_CUDA_COMPRESSION_OPTION "-Xfatbin=-compress-all")
        elseif (FASTLLM_CUDA_COMPRESSION MATCHES "^(size|speed|balance|default|none)$")
            if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
                message(FATAL_ERROR "FASTLLM_CUDA_COMPRESSION requires CUDA 12.8+; use legacy with older compilers")
            endif()
            set(FASTLLM_CUDA_COMPRESSION_OPTION "--compress-mode=${FASTLLM_CUDA_COMPRESSION}")
        else()
            message(FATAL_ERROR "Unknown FASTLLM_CUDA_COMPRESSION: ${FASTLLM_CUDA_COMPRESSION}")
        endif()
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:${FASTLLM_CUDA_COMPRESSION_OPTION}>)
    endif()
    set(FASTLLM_CUDA_ARCHITECTURES ${CUDA_ARCH})
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        set(FASTLLM_CUDA_ARCHITECTURES_NORMALIZED "")
        foreach(FASTLLM_CUDA_ARCH IN LISTS FASTLLM_CUDA_ARCHITECTURES)
            if (FASTLLM_CUDA_ARCH STREQUAL "120")
                list(APPEND FASTLLM_CUDA_ARCHITECTURES_NORMALIZED "120f")
            elseif (FASTLLM_CUDA_ARCH STREQUAL "121")
                list(APPEND FASTLLM_CUDA_ARCHITECTURES_NORMALIZED "121f")
            else()
                list(APPEND FASTLLM_CUDA_ARCHITECTURES_NORMALIZED "${FASTLLM_CUDA_ARCH}")
            endif()
        endforeach()
        set(FASTLLM_CUDA_ARCHITECTURES ${FASTLLM_CUDA_ARCHITECTURES_NORMALIZED})
    endif()
    message(STATUS "Effective CUDA architectures: ${FASTLLM_CUDA_ARCHITECTURES}")
    add_compile_definitions(USE_CUDA)
    # FlashInfer requires sm_70+.  The CUDA host compilation pass does not set
    # __CUDA_ARCH__, so a pure legacy build needs an explicit project-wide
    # marker to keep FlashInfer headers out of that pass as well.
    set(FASTLLM_CUDA_LEGACY_ONLY ON)
    foreach(FASTLLM_CUDA_ARCH IN LISTS FASTLLM_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^[0-9]+" FASTLLM_CUDA_ARCH_NUMBER
            "${FASTLLM_CUDA_ARCH}")
        if (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "" OR
            FASTLLM_CUDA_ARCH_NUMBER GREATER_EQUAL 70)
            set(FASTLLM_CUDA_LEGACY_ONLY OFF)
        endif()
    endforeach()
    if (FASTLLM_CUDA_LEGACY_ONLY)
        message(STATUS "FlashInfer kernels: OFF (all CUDA architectures are below sm_70)")
        add_compile_definitions(FASTLLM_CUDA_LEGACY_ONLY)
    endif()
    # Same reasoning for kernels whose device code exists only on sm_80+: the
    # host pass must not reference them when no device pass will define them.
    set(FASTLLM_CUDA_NO_SM80 ON)
    foreach(FASTLLM_CUDA_ARCH IN LISTS FASTLLM_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^[0-9]+" FASTLLM_CUDA_ARCH_NUMBER
            "${FASTLLM_CUDA_ARCH}")
        if (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "" OR
            FASTLLM_CUDA_ARCH_NUMBER GREATER_EQUAL 80)
            set(FASTLLM_CUDA_NO_SM80 OFF)
        endif()
    endforeach()
    if (FASTLLM_CUDA_NO_SM80)
        add_compile_definitions(FASTLLM_CUDA_NO_SM80)
    endif()
    if (CUDA_NO_TENSOR_CORE)
        add_compile_definitions(CUDA_NO_TENSOR_CORE)
    endif()
    if (CUDA_MEM_DEBUG)
        add_compile_definitions(CUDA_MEM_DEBUG)
    endif()
    include_directories(include/devices/cuda)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/devices/cuda/linear/marlin_dense_fp8)
    set(FASTLLM_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass")
    set(FASTLLM_CUTLASS_FP8_ARCH_ENABLED OFF)
    set(FASTLLM_CUTLASS_FP8_SM89_ENABLED OFF)
    set(FASTLLM_CUTLASS_FP8_SM89_BACKEND_ENABLED OFF)
    set(FASTLLM_DEEPGEMM_FP8_SM90_ENABLED OFF)
    set(FASTLLM_CUTLASS_FP8_SM120_ENABLED OFF)
    set(FASTLLM_CUTLASS_FP8_SM121_ENABLED OFF)
    foreach(FASTLLM_CUDA_ARCH IN LISTS FASTLLM_CUDA_ARCHITECTURES)
        # CMake accepts decorated values such as 89-real/89-virtual.  Feature
        # detection must use the numeric architecture instead of requiring the
        # undecorated spelling, otherwise make_whl.sh silently omits the SM89
        # batched FP8 kernel from its multi-architecture wheel.
        string(REGEX MATCH "^[0-9]+" FASTLLM_CUDA_ARCH_NUMBER
            "${FASTLLM_CUDA_ARCH}")
        if (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "90")
            set(FASTLLM_DEEPGEMM_FP8_SM90_ENABLED ON)
        endif()
        if (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "89")
            set(FASTLLM_CUTLASS_FP8_SM89_ENABLED ON)
        endif()
        if (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "120")
            set(FASTLLM_CUTLASS_FP8_SM120_ENABLED ON)
        elseif (FASTLLM_CUDA_ARCH_NUMBER STREQUAL "121")
            set(FASTLLM_CUTLASS_FP8_SM121_ENABLED ON)
        endif()
    endforeach()
    if (NOT CUDA_NO_TENSOR_CORE AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0 AND
        EXISTS "${FASTLLM_CUTLASS_DIR}/include/cutlass/gemm/device/gemm_grouped.h" AND
        (FASTLLM_CUDA_ARCHITECTURES MATCHES "(^|;)75(-real|-virtual)?(;|$)" OR
         ("native" IN_LIST FASTLLM_CUDA_ARCHITECTURES AND CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "(^|;)75(-real|-virtual)?(;|$)")))
        set(FASTLLM_INKLING_GROUPED_SM75 ON)
        set_property(SOURCE src/models/inkling2/experts.cu test/ops/cudaGroupedMxfp8Sm75.cu APPEND PROPERTY
            INCLUDE_DIRECTORIES "${FASTLLM_CUTLASS_DIR}/include")
        set_property(SOURCE src/models/inkling2/experts.cu APPEND PROPERTY
            COMPILE_DEFINITIONS FASTLLM_INKLING_GROUPED_SM75)
    endif()
    if (FASTLLM_CUTLASS_FP8_SM89_ENABLED AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.4)
        set(FASTLLM_CUTLASS_FP8_ARCH_ENABLED ON)
    endif()
    if ((FASTLLM_CUTLASS_FP8_SM120_ENABLED OR FASTLLM_CUTLASS_FP8_SM121_ENABLED) AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        set(FASTLLM_CUTLASS_FP8_ARCH_ENABLED ON)
    endif()
    if (NOT FASTLLM_CUTLASS_DIR STREQUAL "" AND EXISTS "${FASTLLM_CUTLASS_DIR}/include/cutlass/cutlass.h" AND
        FASTLLM_CUTLASS_FP8_ARCH_ENABLED)
        message(STATUS "CUTLASS FP8 kernels: ON (${FASTLLM_CUTLASS_DIR})")
        include_directories("${FASTLLM_CUTLASS_DIR}/include")
        if (EXISTS "${FASTLLM_CUTLASS_DIR}/tools/util/include")
            include_directories("${FASTLLM_CUTLASS_DIR}/tools/util/include")
        endif()
        add_compile_definitions(FASTLLM_ENABLE_CUTLASS_FP8)
        if (FASTLLM_CUTLASS_FP8_SM89_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.4)
            add_compile_definitions(FASTLLM_CUTLASS_FP8_ENABLE_SM89)
            set(FASTLLM_CUTLASS_FP8_SM89_BACKEND_ENABLED ON)
        endif()
        if (FASTLLM_CUTLASS_FP8_SM120_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_compile_definitions(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
        endif()
        if (FASTLLM_CUTLASS_FP8_SM121_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_compile_definitions(FASTLLM_CUTLASS_FP8_ENABLE_SM121)
        endif()
    else()
        message(STATUS "CUTLASS FP8 kernels: OFF (${FASTLLM_CUTLASS_DIR})")
    endif()
    #message(${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
    # Start the large CUTLASS instantiations before the smaller dispatch units.
    set(FASTLLM_CUDA_SOURCES
        src/devices/cuda/linear/fastllm-linear-fp8-cutlass-sm89.cu
        src/devices/cuda/cudadevice.cpp src/devices/cuda/cudadevicebatch.cpp
        src/devices/cuda/cudaworkspace.cpp
        src/devices/cuda/fastllm-cuda-vision.cu
        src/devices/cuda/fastllm-cuda.cu
        src/devices/cuda/fastllm-cuda-mtp.cu
        src/devices/cuda/fastllm-cuda-sampling.cu
        src/devices/cuda/fastllm-kvmem.cu
        src/devices/cuda/fastllm-kvmem-sparse.cu
        src/devices/cuda/fastllm-triton-cuda.cu
        src/devices/cuda/moe/fastllm-mxfp4-ep-graph.cu
        src/devices/cuda/fastllm-ggml-cuda.cu
        src/devices/cuda/fastllm-gguf-mmvq-q.cu
        src/devices/cuda/fastllm-gguf-mmvq-k.cu
        src/devices/cuda/fastllm-gguf-mmvq-iq.cu
        src/devices/cuda/fastllm-gguf-dequant.cu
        src/devices/cuda/fastllm-gguf-t8-extended.cu
        src/devices/cuda/fastllm-gguf-t8-extended-q2_k.cu
        src/devices/cuda/fastllm-gguf-t8-extended-iq2.cu
        src/devices/cuda/fastllm-gguf-t8-extended-iq3.cu
        src/devices/cuda/fastllm-gguf-t8-tiled.cu
        src/devices/cuda/fastllm-gguf-planar.cu
        src/devices/cuda/fastllm-gguf-planar-mixed.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-output.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-q.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-iq1.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-iq2.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-q.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-k.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq1.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq2.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq3_iq4.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-moe-grouped.cu
        src/devices/cuda/gguf_mmq/fastllm-gguf-moe-stream.cu
        src/devices/cuda/attention/fastllm-attention.cu
        src/devices/cuda/attention/fastllm-attention-workspace.cu
        src/devices/cuda/attention/fastllm-attention-output.cu
        src/devices/cuda/attention/fastllm-paged-cache.cu
        src/devices/cuda/attention/fastllm-paged-attention.cu
        src/devices/cuda/attention/fastllm-paged-attention-fp16-bf16.cu
        src/devices/cuda/attention/fastllm-paged-attention-fp8.cu
        src/devices/cuda/attention/fastllm-paged-attention-fp4-fp16.cu
        src/devices/cuda/attention/fastllm-paged-attention-fp4-bf16.cu
        src/devices/cuda/attention/fastllm-mla-paged.cu
        src/devices/cuda/attention/fastllm-hybrid-kda.cu
        src/devices/cuda/fastllm-hybrid-output.cu
        src/devices/cuda/attention/fastllm-hybrid-dsa.cu
        src/devices/cuda/attention/paged/fastllm-paged-attention-native.cu
        src/devices/cuda/linear/fastllm-linear-exl3.cu
        src/devices/cuda/linear/fastllm-linear-fp32.cu
        src/devices/cuda/linear/fastllm-linear-fp16.cu
        src/devices/cuda/linear/fastllm-linear-bf16.cu
        src/devices/cuda/linear/fastllm-decode-linear.cu
        src/devices/cuda/linear/fastllm-rmsnorm-small-linear.cu
        src/devices/cuda/linear/fastllm-norm-linear.cu
        src/devices/cuda/low_latency/norm_linear.cu
        src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
        src/devices/cuda/linear/fastllm-native-nvfp4-layout.cu
        src/devices/cuda/linear/fastllm-gdn-prepare-wy.cu
        src/devices/cuda/linear/fastllm-gdn-input.cu
        src/devices/cuda/linear/fastllm-fp8-linear-add.cu
        src/devices/cuda/linear/fastllm-nvfp4-fused.cu
        src/devices/cuda/linear/fastllm-linear-fp8.cu
        src/devices/cuda/linear/fastllm-linear-fp8-marlin.cu
        src/devices/cuda/linear/fastllm-linear-nvfp4-marlin.cu
        src/devices/cuda/linear/fastllm-compact-nvfp4-marlin.cu
        src/devices/cuda/linear/fastllm-marlin-fp8-dense.cu
        src/devices/cuda/linear/fastllm-disk-mxfp4-marlin.cu
        src/devices/cuda/linear/fastllm-linear-fp8-cutlass.cu
        src/devices/cuda/moe/fastllm-moe-fp8.cu
        src/devices/cuda/moe/fastllm-moe-cache.cu
        src/devices/cuda/moe/fastllm-moe-gguf-cache.cu
        src/devices/cuda/moe/fastllm-disk-moe-async.cu
        src/devices/cuda/moe/fastllm-moe-v41-gguf.cu
        src/devices/cuda/moe/fastllm-block16-experts.cu
        src/devices/cuda/moe/fastllm-moe-vllm-marlin.cu
        src/devices/cuda/moe/fastllm-moe-nvfp4-sm75.cu
        src/devices/cuda/linear/fastllm-linear-int8.cu
        src/devices/cuda/linear/fastllm-linear-int4.cu
        src/devices/cuda/linear/fastllm-linear-int4group.cu
        src/devices/cuda/linear/fastllm-marlin.cu
        src/devices/cuda/linear/fastllm-linear-int4nozero.cu
        src/devices/cuda/models/glm5-next-dsa.cpp
        src/devices/cuda/linear/fastllm-hybrid-bf16.cu
        src/devices/cuda/models/glm5-hybrid-prefill.cu
        src/devices/cuda/ernie55/kernels.cu
        src/devices/cuda/ernie55/pages.cu
        src/devices/cuda/models/dots3-note-kernels.cu
        src/devices/cuda/models/naive-n05-kernels.cu
        src/devices/cuda/models/naive-n05-experts.cu
        src/devices/cuda/models/sensenova-loop.cu
        src/models/inkling2/runtime.cu src/models/inkling2/experts.cu src/models/inkling2/vision.cu
        src/devices/cuda/models/deepseekv4-kernels.cu
        src/devices/cuda/models/deepseekv41-kernels.cu
        src/devices/cuda/models/deepseekv41-commit.cu
        src/devices/cuda/models/deepseekv41-engram.cu
        src/devices/cuda/models/deepseekv41-reference.cu
        src/devices/cuda/models/deepseekv41-dspark-kernels.cu
        src/devices/cuda/moe/fastllm-moe-bf16.cu
        src/devices/cuda/moe/fastllm-moe16.cu
        src/devices/cuda/fastllm-norm.cu
        src/devices/cuda/fastllm-router.cu
        src/devices/cuda/models/clover-kernels.cu
        src/devices/cuda/models/clover-attention.cu
        src/devices/cuda/models/qwen4-hc-q8.cu
        src/devices/cuda/models/qwen4-kernels.cu)

    # The published E4M3 checkpoint uses cuda_fp8.h from CUDA 11.8.
    if (NOT USE_ROCM AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.8)
        set(HY4_CUDA_SOURCES src/devices/cuda/models/hy4-flash.cu
            src/devices/cuda/models/hy4-flash-gpu-graph.cu src/devices/cuda/models/hy4-flash-hybrid-graph.cu)
        list(APPEND FASTLLM_CUDA_SOURCES ${HY4_CUDA_SOURCES})
        set_property(SOURCE src/models/hy4_flash.cpp src/models/hy4_flash_gpu.cpp
            src/models/hy4_flash_hybrid.cpp src/models/hy4_flash_kv.cpp ${HY4_CUDA_SOURCES}
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_HY4_CUDA)
    endif()

    # Portable CUDA MMA/SIMT adapters have no specialized backend dependency.
    # HIP retains its current Dense operators; CUDA PTX is not a HIP backend.
    if (NOT USE_ROCM)
        list(APPEND FASTLLM_CUDA_SOURCES
            src/devices/cuda/low_latency/dense.cu
            src/devices/cuda/linear/fastllm-decode-dense.cu)
    endif()

    set_source_files_properties(src/devices/cuda/models/deepseekv41-reference.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")

    # ExLlamaV3-derived EXL3 kernels, adapted via Project Maya (MIT).
    # Origin and import provenance: third_party/maya_exl3/NOTICE.txt.
    # CPU, ROCm, and CUDA_NO_TENSOR_CORE retain Fastllm's portable operators.
    if (NOT USE_ROCM AND NOT CUDA_NO_TENSOR_CORE)
        add_compile_definitions(FASTLLM_USE_MAYA_EXL3)
        include_directories(third_party/maya_exl3/include)
        list(APPEND FASTLLM_CUDA_SOURCES
            src/devices/cuda/linear/fastllm-linear-exl3-maya.cu
            third_party/maya_exl3/src/exl3.cu
            third_party/maya_exl3/src/exl3_legacy.cu)
    endif()

    if (FASTLLM_DEEPGEMM_FP8_SM90_ENABLED AND NOT CUDA_NO_TENSOR_CORE AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8 AND
        EXISTS "${FASTLLM_CUTLASS_DIR}/include/cutlass/cutlass.h")
        set(FASTLLM_NAIVE_SM90_ENABLED ON)
        set(FASTLLM_CUDA_SM90_SOURCES
            src/devices/cuda/linear/fastllm-linear-fp8-sm90.cu
            src/devices/cuda/linear/fastllm-linear-fp8-decode-sm90.cu
            src/devices/cuda/linear/fastllm-linear-fp8-perchannel-sm90.cu
            src/devices/cuda/linear/fastllm-linear-fp8-block32-sm90.cu)
        set_property(SOURCE src/devices/cuda/cudadevice.cpp
            src/devices/cuda/linear/fastllm-linear-fp8.cu
            src/devices/cuda/linear/fastllm-linear-fp8-marlin.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DEEPGEMM_FP8_SM90)
        set_property(SOURCE src/devices/multicuda/fastllm-naive-context-indexer.cpp
            src/devices/multicuda/fastllm-custom-allreduce.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY)
        message(STATUS "Hopper SM90 DeepGEMM FP8 linear: ON")
    endif()

    # Native WGMMA kernels have no CUTLASS or compiler-service dependency.
    if (NOT CUDA_NO_TENSOR_CORE AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8 AND
        (FASTLLM_DEEPGEMM_FP8_SM90_ENABLED OR
         ("native" IN_LIST FASTLLM_CUDA_ARCHITECTURES AND
          CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "(^|;)90(-real|-virtual)?(;|$)")))
        list(APPEND FASTLLM_CUDA_SM90_SOURCES
            src/devices/cuda/models/naive-n05-qkv.cu
            src/devices/cuda/models/naive-n05-dense-sm90.cu
            src/devices/cuda/models/naive-n05-indexer.cu
            src/devices/cuda/moe/fastllm-moe16-wgmma.cu)
        set_property(SOURCE src/devices/cuda/models/naive-n05-kernels.cu
            APPEND PROPERTY COMPILE_DEFINITIONS
                FASTLLM_ENABLE_NAIVE_QKV_SM90 FASTLLM_ENABLE_NAIVE_INDEXER_SM90)
        set_property(SOURCE src/devices/multicuda/fastllm-naive-experts.cpp
            src/devices/cuda/fastllm-cuda.cu
            src/devices/cuda/linear/fastllm-linear-bf16.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_DENSE_SM90)
        set_property(SOURCE src/devices/cuda/moe/fastllm-moe16.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_MOE16_SM90)
    endif()

    # Embed only the pinned kernel headers; no Python/JIT/runtime dependency.
    set(FASTLLM_MIMO_MEGA_ARCHS "")
    if (UNIX AND NOT APPLE AND NOT USE_ROCM AND NOT CUDA_NO_TENSOR_CORE AND
        EXISTS "${FASTLLM_CUTLASS_DIR}/include/cutlass/cutlass.h")
        set(FASTLLM_MIMO_MEGA_REQUESTED_ARCHS ${FASTLLM_CUDA_ARCHITECTURES})
        if ("native" IN_LIST FASTLLM_CUDA_ARCHITECTURES)
            list(APPEND FASTLLM_MIMO_MEGA_REQUESTED_ARCHS ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
        endif()
        foreach(arch IN LISTS FASTLLM_MIMO_MEGA_REQUESTED_ARCHS)
            string(REGEX MATCH "^[0-9]+" number "${arch}")
            if (number STREQUAL "90" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
                list(APPEND FASTLLM_MIMO_MEGA_ARCHS 90)
            elseif ((number STREQUAL "100" OR number STREQUAL "103") AND
                    CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
                list(APPEND FASTLLM_MIMO_MEGA_ARCHS ${number})
            endif()
        endforeach()
    endif()
    if (FASTLLM_MIMO_MEGA_ARCHS)
        list(REMOVE_DUPLICATES FASTLLM_MIMO_MEGA_ARCHS)
        set(FASTLLM_MIMO_EP8_MEGA_ENABLED ON)
        set_property(SOURCE src/devices/cuda/cudadevice.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_MIMO_EP8_MEGA)
        message(STATUS "MiMo EP4/EP8 built-in MegaMoE architectures: ${FASTLLM_MIMO_MEGA_ARCHS}")
    endif()

    # FlashInfer's DeepSeek-V4 sparse MLA decode kernel uses SM120-only
    # block-scaled FP8 MMA instructions.  Compile it as a separate fatbin so a
    # multi-architecture FastLLM build keeps the generic sparse-attention path
    # for older GPUs instead of embedding unsupported PTX in their code.
    if (FASTLLM_CUTLASS_FP8_SM120_ENABLED AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        include_directories(
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm/include")
        set(FASTLLM_DSV4_SPARSE_MLA_SM120_SOURCE
            src/devices/cuda/models/fastllm-deepseekv4-sparse-mla-sm120.cu)
        set(FASTLLM_DSV4_MOE_DEEPGEMM_SM120_SOURCE
            src/devices/cuda/moe/fastllm-moe-deepgemm-sm120.cu)
        set(FASTLLM_DSV4_WOA_DEEPGEMM_SM120_SOURCE
            src/devices/cuda/models/fastllm-deepseekv4-woa-deepgemm-sm120.cu)
        set(FASTLLM_CUDA_SM120_SOURCES
            ${FASTLLM_DSV4_SPARSE_MLA_SM120_SOURCE}
            ${FASTLLM_DSV4_MOE_DEEPGEMM_SM120_SOURCE}
            src/devices/cuda/moe/fastllm-mxfp4-ep-generic.cu
            ${FASTLLM_DSV4_WOA_DEEPGEMM_SM120_SOURCE}
            src/devices/cuda/linear/fastllm-linear-fp8-mxfp8.cu
            src/devices/cuda/moe/fastllm-moe-mxfp4-sm120.cu
            src/devices/cuda/linear/fastllm-native-nvfp4-tma-sm120.cu)
        if (NOT CUDA_NO_TENSOR_CORE AND
            EXISTS "${FASTLLM_CUTLASS_DIR}/include/cutlass/gemm/device/gemm.h")
            list(APPEND FASTLLM_CUDA_SM120_SOURCES src/devices/cuda/linear/fastllm-bf16-attention-sm120.cu)
            if (EXISTS "${FASTLLM_CUTLASS_DIR}/tools/util/include/cutlass/util/packed_stride.hpp")
                list(APPEND FASTLLM_CUDA_SM120_SOURCES src/devices/cuda/linear/fastllm-fp8-scaled-half-sm120.cu)
                set(FASTLLM_GROUPED_SM120_SOURCES
                    src/devices/cuda/moe/fastllm-grouped-nvfp4-sm120.cu
                    src/devices/cuda/moe/fastllm-grouped-mxfp8-sm120.cu
                    src/devices/cuda/moe/fastllm-grouped-block-fp8-sm120.cu)
                list(APPEND FASTLLM_CUDA_SM120_SOURCES ${FASTLLM_GROUPED_SM120_SOURCES})
                set_property(SOURCE src/devices/cuda/cudadevice.cpp APPEND PROPERTY
                    COMPILE_DEFINITIONS FASTLLM_HAS_GROUPED_BLOCK_FP8_SM120)
                set_property(SOURCE ${FASTLLM_GROUPED_SM120_SOURCES} APPEND PROPERTY
                    INCLUDE_DIRECTORIES "${FASTLLM_CUTLASS_DIR}/tools/util/include")
                set_property(SOURCE src/models/inkling2/experts.cu test/ops/cudaRoutedNvfp4Sm120.cu APPEND PROPERTY
                    COMPILE_DEFINITIONS FASTLLM_INKLING_GROUPED_SM120)
            endif()
            set_property(SOURCE src/devices/cuda/linear/fastllm-linear-bf16.cu APPEND PROPERTY
                COMPILE_DEFINITIONS FASTLLM_HAS_BF16_MMA_SM120)
        endif()
        if (";${FASTLLM_CUDA_ARCHITECTURES};" MATCHES ";120[af](-real)?;")
            set_property(SOURCE src/devices/multicuda/fastllm-custom-allreduce.cu
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_VERIFY_SM120)
        endif()
        if (NOT CUDA_NO_TENSOR_CORE)
            list(APPEND FASTLLM_CUDA_SM120_SOURCES src/devices/cuda/linear/fastllm-basalt-i8-sm120.cu
                src/devices/cuda/models/qwen4-gdn-prefill-sm120.cu
                src/devices/cuda/models/qwen4-hc-prefill-sm120.cu
                src/devices/cuda/models/qwen4-w8a16-prefill-sm120.cu
                src/devices/cuda/linear/fastllm-fp8-small-sm120.cu
                src/devices/cuda/moe/fastllm-nvfp4-tma-moe-sm120.cu)
            set_property(SOURCE src/models/qwen4_exp_gdn.cpp
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_QWEN4_GDN_SM120)
            set_property(SOURCE src/models/qwen4_exp.cpp src/devices/cuda/models/qwen4-hc-q8.cu
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_QWEN4_HC_SM120)
            set_property(SOURCE src/devices/cuda/linear/fastllm-linear-fp16.cu src/devices/cuda/models/qwen4-fusion-backend.cpp
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_QWEN4_W8A16_SM120)
            set_property(SOURCE src/devices/cuda/cudadevice.cpp src/devices/cuda/linear/fastllm-linear-fp8.cu
                src/devices/cuda/models/qwen4-fusion-backend.cpp
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_FP8_SMALL_SM120)
            set_property(SOURCE src/devices/cuda/moe/fastllm-moe-vllm-marlin.cu
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120)
            set_property(SOURCE src/fastllm.cpp src/model.cpp src/models/qwen4_exp.cpp third_party/gguf/basalt.cpp
                src/devices/cuda/fastllm-ggml-cuda.cu src/devices/cuda/linear/fastllm-linear-fp16.cu
                APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_BASALT_I8_SM120)
        endif()
        set_property(SOURCE src/fastllm.cpp src/models/deepseekv41.cpp src/models/deepseekv41_dspark.cpp
            src/devices/multicuda/multicudadevice.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_CUTLASS_MXFP8_SM120)
        set_property(SOURCE src/devices/cuda/cudadevice.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DSV41_MXFP4_SM120)
        set_source_files_properties(
            src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
            PROPERTIES COMPILE_DEFINITIONS FASTLLM_NATIVE_PREFILL_SM120)
        if ("src/devices/cuda/linear/fastllm-fp8-scaled-half-sm120.cu" IN_LIST FASTLLM_CUDA_SM120_SOURCES)
            set_property(SOURCE src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu APPEND PROPERTY
                COMPILE_DEFINITIONS FASTLLM_HAS_FP8_SCALED_HALF_SM120)
        endif()
        add_compile_definitions(FASTLLM_ENABLE_DSV4_SPARSE_MLA_SM120)
        add_compile_definitions(FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120)
        add_compile_definitions(FASTLLM_ENABLE_DSV4_WOA_DEEPGEMM_SM120)
        message(STATUS "DeepSeek-V4 SM120 sparse MLA kernel: ON")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM MoE kernel: ON")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM WoA kernel: ON")
    else()
        message(STATUS "DeepSeek-V4 SM120 sparse MLA kernel: OFF")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM MoE kernel: OFF")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM WoA kernel: OFF")
    endif()

    # These C++ units include CUDA runtime/driver headers without going through nvcc.
    set_property(SOURCE src/devices/multicuda/fastllm-naive-experts.cpp
        src/devices/cuda/models/glm5-next-dsa.cpp src/models/clover.cpp src/models/clover_parallel.cpp
        src/models/naive_n05_flash.cpp src/models/naive_n05_tp.cpp src/models/naive_n05_kvmem.cpp src/models/naive_n05_pd.cpp
        APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
    # GLM53 prefill uses architecture-specific register and matrix-load
    # instructions. Keep its newer FlashInfer headers private to this target.
    if (FASTLLM_CUTLASS_FP8_SM120_ENABLED AND NOT CUDA_NO_TENSOR_CORE AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        set(FASTLLM_GLM53_FLASHINFER_SM120_ENABLED ON)
        set_property(SOURCE src/devices/cuda/models/glm5-next-dsa.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_GLM53_FLASHINFER_SM120)
        message(STATUS "GLM53 FlashInfer sparse prefill: ON (sm_120a)")
    else()
        message(STATUS "GLM53 FlashInfer sparse prefill: OFF (BF16 DSA fallback)")
    endif()

    # Keep DSV4.1's pinned headers and architecture-specific cubins isolated.
    if ((FASTLLM_CUTLASS_FP8_SM120_ENABLED OR FASTLLM_CUTLASS_FP8_SM121_ENABLED)
        AND NOT CUDA_NO_TENSOR_CORE AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        set(FASTLLM_DSV41_FLASHINFER_SM12X ON)
        set_property(SOURCE src/devices/cuda/models/deepseekv41-kernels.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DSV41_FLASHINFER_SM120)
    endif()

    if (FASTLLM_DSV41_FLASHINFER_SM12X OR "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        set(FASTLLM_DSV41_FLASHINFER_ENABLED ON)
        set_property(SOURCE src/devices/cuda/models/deepseekv41-kernels.cu
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DSV41_FLASHINFER_DECODE)
    endif()

    # Marlin 内核需要 sm_75+，但通过 __CUDA_ARCH__ 宏保护可在低算力（如 sm_70）下编译为占位实现，
    # 运行期再根据设备算力回退到朴素 int4 linear，因此这里始终编译 marlin.cu 以兼容多 CUDA_ARCH 打包。

    # SM70 (V100) AWQ/FP8/NVFP4 A16: 移植的 TurboMind s884 内核子集 + fastllm 对接层。
    # 仅在编译目标包含 sm_70 时编译；其它算力下这些 .cu 编译为占位实现（运行期不调度）。
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/turbomind)
    set(TURBOMIND_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/turbomind/src/turbomind)
    set(FASTLLM_CUDA_SOURCES ${FASTLLM_CUDA_SOURCES}
        src/devices/cuda/awq_sm70/fastllm-awq-sm70.cu
        src/devices/cuda/awq_sm70/tm_registry_sm70.cu
        ${TURBOMIND_ROOT}/core/check.cc
        ${TURBOMIND_ROOT}/core/layout.cc
        ${TURBOMIND_ROOT}/core/context.cc
        ${TURBOMIND_ROOT}/core/allocator.cc
        ${TURBOMIND_ROOT}/core/buffer.cc
        ${TURBOMIND_ROOT}/core/stream.cc
        ${TURBOMIND_ROOT}/utils/logger.cc
        ${TURBOMIND_ROOT}/utils/parser.cc
        ${TURBOMIND_ROOT}/kernels/gemm/gemm.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel.cu
        ${TURBOMIND_ROOT}/kernels/gemm/dispatch_cache.cu
        ${TURBOMIND_ROOT}/kernels/gemm/context.cu
        ${TURBOMIND_ROOT}/kernels/gemm/convert_v3.cu
        ${TURBOMIND_ROOT}/kernels/gemm/cast.cu
        ${TURBOMIND_ROOT}/kernels/gemm/unpack.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/cache_utils.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/measurer.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/sampler.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/stopping_criterion.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/params.cc
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_4.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_8.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_16.cu)

    # TurboMind 的 .cc 为主机代码但依赖 CUDA 头文件，强制用 nvcc 编译以获得 CUDA include/链接。
    set_source_files_properties(
        ${TURBOMIND_ROOT}/core/check.cc
        ${TURBOMIND_ROOT}/core/layout.cc
        ${TURBOMIND_ROOT}/core/context.cc
        ${TURBOMIND_ROOT}/core/allocator.cc
        ${TURBOMIND_ROOT}/core/buffer.cc
        ${TURBOMIND_ROOT}/core/stream.cc
        ${TURBOMIND_ROOT}/utils/logger.cc
        ${TURBOMIND_ROOT}/utils/parser.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/stopping_criterion.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/params.cc
        PROPERTIES LANGUAGE CUDA)

    include_directories(include/devices/multicuda)
    set(FASTLLM_CUDA_SOURCES ${FASTLLM_CUDA_SOURCES}
        src/devices/multicuda/multicudadevice.cpp
        src/devices/multicuda/fastllm-naive-context-indexer.cpp
        src/devices/multicuda/fastllm-naive-experts.cpp
        src/devices/multicuda/fastllm-draft-verify.cpp
        src/devices/multicuda/parallel_runtime.cu
        src/devices/multicuda/fastllm-multicuda.cu
        src/devices/multicuda/fastllm-custom-allreduce.cu)

    add_compile_definitions(FASTLLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    set(FASTLLM_LINKED_LIBS ${FASTLLM_LINKED_LIBS} cublasLt cublas nccl cuda)
    if (MAKE_WHL_X86 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        find_library(FASTLLM_WHEEL_LZMA NAMES liblzma.a)
        if (NOT FASTLLM_WHEEL_LZMA)
            message(FATAL_ERROR "The Linux wheel build needs liblzma-dev")
        endif()
        set_property(SOURCE src/devices/cuda/moe/fastllm-mxfp4-ep-graph.cu APPEND PROPERTY
            COMPILE_DEFINITIONS FASTLLM_PACKED_EP_CUBINS)
        list(APPEND FASTLLM_LINKED_LIBS "${FASTLLM_WHEEL_LZMA}")
        set(BUILD_INFO_PACKED_EP_CUBINS true)
    endif()
    set(CMAKE_CUDA_ARCHITECTURES ${FASTLLM_CUDA_ARCHITECTURES})
endif()

if(BUILD_HY_NOMAS OR BUILD_QWEN_IMAGE OR BUILD_LINGBOT_WORLD OR BUILD_MINIMAX_H3)
    add_subdirectory(src/models/hy_nomas)
endif()
if(BUILD_QWEN_IMAGE)
    add_subdirectory(src/models/qwen_image)
endif()
if(BUILD_LINGBOT_WORLD)
    add_subdirectory(src/models/lingbot_world)
endif()
if(BUILD_MINIMAX_H3)
    add_subdirectory(src/models/minimax_h3)
endif()
if(BUILD_DUO)
    add_subdirectory(src/models/duo)
endif()

# Media targets above keep their own PTX policy: some use PTX to cover GPUs
# beyond their single native target. Only the LLM targets below opt out.
set(FASTLLM_LLM_CUDA_ARCH_SUFFIX "")
if(USE_CUDA AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT FASTLLM_LLM_CUDA_PTX)
    set(CMAKE_CUDA_ARCHITECTURES "")
    foreach(arch IN LISTS FASTLLM_CUDA_ARCHITECTURES)
        if(NOT arch MATCHES "^([0-9]+[af]?)(-real)?$")
            message(FATAL_ERROR
                "FASTLLM_LLM_CUDA_PTX=OFF requires explicit native architectures; "
                "enable PTX for '${arch}'")
        endif()
        list(APPEND CMAKE_CUDA_ARCHITECTURES "${CMAKE_MATCH_1}-real")
    endforeach()
    set(FASTLLM_LLM_CUDA_ARCH_SUFFIX "-real")
endif()

if(USE_ROCM)
    list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/third_party/hipify_torch/cmake")
    include(Hipify)
    enable_language(HIP)

    # remove target hip dirs first
    EXECUTE_PROCESS(COMMAND rm -rf ${PROJECT_SOURCE_DIR}/src/devices/hip)
    EXECUTE_PROCESS(COMMAND rm -rf ${PROJECT_SOURCE_DIR}/src/devices/multihip)
    hipify(CUDA_SOURCE_DIR ${PROJECT_SOURCE_DIR}/src/devices/cuda HIP_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/devices/hip")
    hipify(CUDA_SOURCE_DIR ${PROJECT_SOURCE_DIR}/src/devices/multicuda HIP_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/devices/multihip")
    include_directories(include/devices/cuda)
    include_directories(include/devices/multicuda)
    set(FASTLLM_CUDA_SOURCES src/devices/cuda/cudadevice.cpp src/devices/cuda/cudadevicebatch.cpp
        src/devices/hip/fastllm-hip.hip src/devices/hip/fastllm-ggml-hip.hip
        src/devices/hip/fastllm-gguf-dequant.hip
        src/devices/hip/fastllm-gguf-mmvq-q.hip
        src/devices/hip/fastllm-gguf-mmvq-k.hip
        src/devices/hip/fastllm-gguf-mmvq-iq.hip
        src/devices/multicuda/fastllm-naive-context-indexer.cpp
        src/devices/multicuda/fastllm-naive-experts.cpp
        src/devices/multicuda/multicudadevice.cpp src/devices/multihip/fastllm-multihip.hip)
    add_compile_definitions(USE_ROCM)
    add_compile_definitions(USE_CUDA)
    if (DEFINED $ENV{ROCM_PATH})
        set(ROCM_PATH $ENV{ROCM_PATH})
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
    set(CMAKE_HIP_COMPILER_ROCM_ROOT ${ROCM_PATH})
    set(CMAKE_CXX_COMPILER "${CMAKE_HIP_COMPILER_ROCM_ROOT}/bin/amdclang++")
    message(STATUS "CMAKE_HIP_COMPILER_ROCM_ROOT: ${CMAKE_HIP_COMPILER_ROCM_ROOT}")
    message(STATUS "CMAKE_HIP_COMPILER: ${CMAKE_HIP_COMPILER}")
    message(STATUS "CMAKE_CXX_COMPILER: ${CMAKE_CXX_COMPILER}")
    
    set(CMAKE_PREFIX_PATH ${ROCM_PATH})
    find_package(hip REQUIRED) 
    find_package(hipblas REQUIRED)
    find_package(rocprim REQUIRED)
    list(APPEND FASTLLM_LINKED_LIBS hip::device roc::hipblas roc::rocprim)
    set(CMAKE_HIP_ARCHITECTURES ${ROCM_ARCH})
    add_compile_definitions(HIPBLAS_V2)

    # Check if gfx906(MI50) is in the architecture list
    set(HAS_MI50_IN_TARGETS FALSE)
    foreach(ARCH IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(${ARCH} STREQUAL "gfx906")
            set(HAS_MI50_IN_TARGETS TRUE)
            break()
        endif()
    endforeach()
    
    # Enable MI50 workaround if MI50 is detected or in target architectures
    if(ROCM_HAS_MI50 OR HAS_MI50_IN_TARGETS)
        add_compile_definitions(USE_MI50_WORKAROUND)
        add_compile_definitions(HIP_NO_TENSOR_CORE)
        message(STATUS "MI50 support enabled (USE_MI50_WORKAROUND defined)")
    endif()
endif()

if (USE_CUDA OR USE_ROCM)
    list(APPEND FASTLLM_CUDA_SOURCES src/devices/cuda/models/naive-n05-draft-backend.cpp
        src/devices/cuda/models/qwen4-fusion-backend.cpp)
endif()

if (USE_IVCOREX)
    set(FASTLLM_LINKED_LIBS ${FASTLLM_LINKED_LIBS} cudart)
    set(CMAKE_CUDA_ARCHITECTURES ${IVCOREX_ARCH})
endif()

if (USE_TFACC)
    #execute_process(
    #    COMMAND "./insmodTFDriver.sh"
    #    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/thinkforce"
    #)

    add_compile_definitions(USE_TFACC)
    set(FASTLLM_TFACC_SOURCES src/devices/tfacc/tfaccdevice.cpp src/devices/tfacc/fastllm-tfacc.cpp)
    include_directories(include/devices/tfacc)
endif()

if (USE_NUMAS)
    add_compile_definitions(USE_NUMAS)
    set(FASTLLM_CXX_SOURCES ${FASTLLM_CXX_SOURCES} src/devices/numas/numasdevice.cpp src/devices/numas/numas.cpp)
    include_directories(include/devices/numas)
    set(FASTLLM_LINKED_LIBS ${FASTLLM_LINKED_LIBS} numa)
endif()

if (USE_TOPS) # For suiyuan
    add_compile_definitions(USE_TOPS)
    set(FASTLLM_TOPS_SOURCES src/devices/tops/topsdevice.cpp)
    include_directories(include/devices/tops)

    include_directories(/usr/include/gcu/)
    include_directories(/opt/tops/include)
    include_directories(/usr/include/gcu/topsdnn)
    include_directories(/usr/src/topsaten_samples/common)

    link_directories(/usr/lib)
    link_directories(/opt/tops/lib)
    set(FASTLLM_LINKED_LIBS ${FASTLLM_LINKED_LIBS} topsaten /opt/tops/lib/libtopsrt.so)
    #target_link_libraries(main rtcu)
endif()

if (FASTLLM_CUDA_SM90_SOURCES)
    add_library(fastllm_cuda_sm90 OBJECT ${FASTLLM_CUDA_SM90_SOURCES})
    set_target_properties(fastllm_cuda_sm90 PROPERTIES
        CUDA_ARCHITECTURES "90a${FASTLLM_LLM_CUDA_ARCH_SUFFIX}" POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_cuda_sm90 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/trtllm_deep_gemm/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    set(FASTLLM_CUDA_SM90_OBJECTS $<TARGET_OBJECTS:fastllm_cuda_sm90>)
endif()

if (FASTLLM_CUDA_SM120_SOURCES)
    # CUDA_ARCHITECTURES is a target property.  Setting it on source files is
    # ignored by CMake, which made these SM120-only kernels inherit every
    # project architecture (including compute_60).  Keep them in a dedicated
    # object target so nvcc sees only compute_120f for these translation units.
    add_library(fastllm_cuda_sm120 OBJECT ${FASTLLM_CUDA_SM120_SOURCES})
    set_target_properties(fastllm_cuda_sm120 PROPERTIES
        CUDA_ARCHITECTURES "120f${FASTLLM_LLM_CUDA_ARCH_SUFFIX}"
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_cuda_sm120 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
        "${FASTLLM_CUTLASS_DIR}/include")
    set(dp_dsa_source src/devices/cuda/models/naive-n05-dp-dsa-verify.cu)
    set(dp_draft_source src/devices/cuda/models/naive-n05-draft-replica.cu)
    if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR FASTLLM_NAIVE_SM90_ENABLED)
        # Both architectures share one host launcher and one graph node.
        set_property(SOURCE ${dp_dsa_source} ${dp_draft_source} APPEND PROPERTY COMPILE_OPTIONS
            "--generate-code=arch=compute_120f,code=sm_120f")
    else()
        target_sources(fastllm_cuda_sm120 PRIVATE ${dp_dsa_source} ${dp_draft_source})
        set_property(SOURCE ${dp_dsa_source} ${dp_draft_source} APPEND PROPERTY COMPILE_OPTIONS
            "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
        set_property(SOURCE ${dp_dsa_source} APPEND PROPERTY INCLUDE_DIRECTORIES
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_dsa/include")
        set_property(SOURCE ${dp_dsa_source} APPEND PROPERTY COMPILE_OPTIONS
            "--expt-relaxed-constexpr")
    endif()
    set(FASTLLM_CUDA_SM120_OBJECTS $<TARGET_OBJECTS:fastllm_cuda_sm120>)
endif()

if (FASTLLM_MIMO_EP8_MEGA_ENABLED)
    add_library(fastllm_mimo_mega_dispatch OBJECT
        src/devices/cuda/moe/fastllm-mimo-mega-dispatch.cu)
    set_target_properties(fastllm_mimo_mega_dispatch PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set(FASTLLM_MIMO_EP8_MEGA_OBJECTS $<TARGET_OBJECTS:fastllm_mimo_mega_dispatch>)
    if ("90" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        set_property(SOURCE src/devices/multicuda/fastllm-naive-experts.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_TP_MEGAMOE)
        add_library(fastllm_mimo_ep8_mega OBJECT src/devices/cuda/moe/fastllm-mimo-ep8-mega.cu
            src/devices/cuda/moe/fastllm-mxfp4-ep.cu)
        set_target_properties(fastllm_mimo_ep8_mega PROPERTIES
            CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
        target_include_directories(fastllm_mimo_ep8_mega BEFORE PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_ep8/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_mxfp4/include"
            "${FASTLLM_CUTLASS_DIR}/include")
        target_compile_options(fastllm_mimo_ep8_mega PRIVATE
            "--generate-code=arch=compute_90a,code=sm_90a"
            "--ptxas-options=--register-usage-level=10")
        target_compile_definitions(fastllm_mimo_mega_dispatch PRIVATE FASTLLM_MIMO_MEGA_SM90)
        list(APPEND FASTLLM_MIMO_EP8_MEGA_OBJECTS $<TARGET_OBJECTS:fastllm_mimo_ep8_mega>)
    endif()
    if ("100" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        add_library(fastllm_mimo_mega_sm100 OBJECT src/devices/cuda/moe/fastllm-mimo-mega-sm100.cu)
        set_target_properties(fastllm_mimo_mega_sm100 PROPERTIES
            CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
        target_include_directories(fastllm_mimo_mega_sm100 BEFORE PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/include"
            "${FASTLLM_CUTLASS_DIR}/include")
        # Avoid nvcc -arch shorthand: its generic PTX cannot encode tcgen05.
        foreach(arch IN ITEMS 100 103)
            if ("${arch}" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
                target_compile_options(fastllm_mimo_mega_sm100 PRIVATE
                    "--generate-code=arch=compute_${arch}a,code=sm_${arch}a")
                target_compile_definitions(fastllm_mimo_mega_sm100 PRIVATE FASTLLM_MIMO_MEGA_ARCH${arch})
            endif()
        endforeach()
        target_compile_options(fastllm_mimo_mega_sm100 PRIVATE "--expt-relaxed-constexpr")
        target_compile_definitions(fastllm_mimo_mega_dispatch PRIVATE FASTLLM_MIMO_MEGA_SM100)
        list(APPEND FASTLLM_MIMO_EP8_MEGA_OBJECTS $<TARGET_OBJECTS:fastllm_mimo_mega_sm100>)
    endif()
endif()

# Native Blackwell Indexer; no Python compiler or additional runtime library.
if ("100" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
    add_library(fastllm_naive_indexer_sm100 OBJECT src/devices/cuda/models/naive-n05-indexer-sm100.cu)
    set_target_properties(fastllm_naive_indexer_sm100 PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_naive_indexer_sm100 BEFORE PRIVATE "${FASTLLM_CUTLASS_DIR}/include")
    foreach(arch IN ITEMS 100 103)
        if ("${arch}" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
            target_compile_options(fastllm_naive_indexer_sm100 PRIVATE "--generate-code=arch=compute_${arch}a,code=sm_${arch}a")
        endif()
    endforeach()
    target_compile_options(fastllm_naive_indexer_sm100 PRIVATE "--expt-relaxed-constexpr")
    set_property(SOURCE src/devices/cuda/models/naive-n05-kernels.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_INDEXER_SM100)
    set(FASTLLM_NAIVE_INDEXER_OBJECTS $<TARGET_OBJECTS:fastllm_naive_indexer_sm100>)

    add_library(fastllm_dsa_blackwell OBJECT src/devices/cuda/models/naive-n05-dsa-blackwell.cu)
    set_target_properties(fastllm_dsa_blackwell PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_dsa_blackwell BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer"
        "${FASTLLM_CUTLASS_DIR}/include" "${FASTLLM_CUTLASS_DIR}/tools/util/include")
    target_compile_options(fastllm_dsa_blackwell PRIVATE "--expt-relaxed-constexpr" "--expt-extended-lambda")
    foreach(arch IN ITEMS 100 103)
        if ("${arch}" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
            target_compile_options(fastllm_dsa_blackwell PRIVATE
                "--generate-code=arch=compute_${arch}a,code=sm_${arch}a")
            target_compile_definitions(fastllm_dsa_blackwell PRIVATE FASTLLM_DSA_ARCH${arch})
        endif()
    endforeach()
    set_property(SOURCE src/devices/cuda/models/naive-n05-kernels.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_BLACKWELL_DSA)
    set(FASTLLM_DSA_BLACKWELL_OBJECTS $<TARGET_OBJECTS:fastllm_dsa_blackwell>)
endif()

# The dense projection has its own SM103a cubin, including in mixed SM100/103 builds.
if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
    add_library(fastllm_mxfp8_linear_sm103 OBJECT src/devices/cuda/linear/fastllm-linear-mxfp8-sm103.cu)
    set_target_properties(fastllm_mxfp8_linear_sm103 PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_mxfp8_linear_sm103 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_mxfp8_linear_sm103 PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a" "--expt-relaxed-constexpr")
    set_property(SOURCE src/devices/cuda/linear/fastllm-linear-fp8.cu
        src/devices/cuda/linear/fastllm-linear-fp8-marlin.cu src/devices/cuda/linear/fastllm-marlin-fp8-dense.cu
        src/devices/cuda/models/deepseekv41-kernels.cu
        src/models/deepseekv41.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_MXFP8_LINEAR_SM103)
    add_library(fastllm_dsv41_mega_sm103 OBJECT src/devices/cuda/moe/fastllm-dsv41-mega.cu)
    set_target_properties(fastllm_dsv41_mega_sm103 PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_dsv41_mega_sm103 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_dsv41_mega_sm103 PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a" "--expt-relaxed-constexpr"
        "--ptxas-options=--register-usage-level=10")
    set_property(SOURCE src/devices/multicuda/multicudadevice.cpp src/devices/cuda/fastllm-cuda.cu
        src/models/deepseekv41_gpu.cpp src/models/deepseekv41_dspark.cpp APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DSV41_SM100_MEGA)
    set(FASTLLM_MXFP8_LINEAR_OBJECTS $<TARGET_OBJECTS:fastllm_mxfp8_linear_sm103>
        $<TARGET_OBJECTS:fastllm_dsv41_mega_sm103>)
endif()

# FlexMoE is a separate optional TP8 backend. Reuse the existing
# CUDA/CUTLASS toolchain and only the pinned NaiveRT arithmetic header subset.
if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
    add_library(fastllm_naive_flex_sm103 OBJECT
        src/devices/cuda/moe/fastllm-naive-flexmoe-sm103.cu)
    set_target_properties(fastllm_naive_flex_sm103 PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_naive_flex_sm103 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_flex/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_naive_flex_sm103 PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a"
        "--expt-relaxed-constexpr" "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
    set(FASTLLM_NAIVE_FLEX_GEOMETRY
        NAIVERT_TP_RANKS=8
        NAIVERT_HIDDEN=4096
        NAIVERT_SM_COUNT=148
        NAIVERT_ROUTED_EXPERTS=256
        NAIVERT_SHARED_EXPERTS=0
        NAIVERT_SELECTED_EXPERTS=8
        NAIVERT_ROUTE_KEPT_GROUPS=8
        NAIVERT_ROUTE_SCALE=1.0
        NAIVERT_NORM_EPS=1e-05
        NAIVERT_DENSE_INTER=2048
        NAIVERT_VOCAB_SHARD=19072
        NAIVERT_EXPERT_WEIGHT_FORMAT=0)
    target_compile_definitions(fastllm_naive_flex_sm103 PRIVATE
        ${FASTLLM_NAIVE_FLEX_GEOMETRY}
        NAIVERT_EXPERT_DOWN_ALLREDUCE_NATIVE_PARALLEL_PEER_POLL=1
        NAIVERT_EXPERT_DOWN_ALLREDUCE_OUTPUTS_PER_TILE=64
        NAIVERT_DOWN_ALLREDUCE_OUTPUTS_PER_TILE=64
        NAIVERT_UNPROJ_O_ALLREDUCE_OUTPUTS_PER_TILE=64
        NAIVERT_UNPROJ_O_ALLREDUCE_PROJECTION_K=1024
        NAIVERT_EXPERT_DOWN_W8A8=1
        NAIVERT_DSA_INDEX_HEADS=16
        NAIVERT_MLA_ROWS_ENABLE_PHASE_TIMERS=0)
    set_property(SOURCE src/devices/multicuda/fastllm-naive-experts.cpp
        src/devices/multicuda/fastllm-custom-allreduce.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_FLEX_SM103)
    set(FASTLLM_NAIVE_FLEX_OBJECTS $<TARGET_OBJECTS:fastllm_naive_flex_sm103>)
    add_library(fastllm_naive_dsa_fused OBJECT src/devices/cuda/models/naive-n05-dsa-fused.cu
        src/devices/cuda/models/naive-n05-dp-dsa-blackwell.cu
        src/devices/cuda/models/naive-n05-dsa-layer.cu)
    set_target_properties(fastllm_naive_dsa_fused PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_naive_dsa_fused BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_dsa/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_naive_dsa_fused PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a" "--expt-relaxed-constexpr"
        "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
    set_property(SOURCE src/devices/multicuda/fastllm-custom-allreduce.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_DSA_FUSED)
    list(APPEND FASTLLM_NAIVE_FLEX_OBJECTS $<TARGET_OBJECTS:fastllm_naive_dsa_fused>)
    add_library(fastllm_shared_flex_sm103 OBJECT
        src/devices/cuda/moe/fastllm-shared-flex-ep.cu
        src/devices/cuda/moe/fastllm-shared-flex-tp.cu
        src/devices/cuda/moe/fastllm-shared-flex-verify8.cu)
    set_property(SOURCE src/devices/cuda/moe/fastllm-shared-flex-verify8.cu APPEND PROPERTY
        COMPILE_DEFINITIONS ${FASTLLM_NAIVE_FLEX_GEOMETRY})
    set_property(SOURCE src/devices/cuda/moe/fastllm-shared-flex-verify8.cu APPEND PROPERTY
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_flex/include;${CMAKE_CURRENT_SOURCE_DIR}/src/devices/cuda/moe")
    set_target_properties(fastllm_shared_flex_sm103 PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_shared_flex_sm103 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/include"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_shared_flex_sm103 PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a" "--expt-relaxed-constexpr")
    target_compile_definitions(fastllm_shared_flex_sm103 PRIVATE FM_RELAXED_MAILBOX=1)
    list(APPEND FASTLLM_NAIVE_FLEX_OBJECTS $<TARGET_OBJECTS:fastllm_shared_flex_sm103>)
    message(STATUS "Naive FlexMoE SM103 TP8: built-in, opt-in at runtime")
endif()

if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR FASTLLM_NAIVE_SM90_ENABLED)
    add_library(fastllm_dp_dsa_verify OBJECT src/devices/cuda/models/naive-n05-dp-dsa-verify.cu)
    set_target_properties(fastllm_dp_dsa_verify PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_dp_dsa_verify BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_dsa/include" "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_dp_dsa_verify PRIVATE
        "--expt-relaxed-constexpr" "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
    if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        target_compile_options(fastllm_dp_dsa_verify PRIVATE "--generate-code=arch=compute_103a,code=sm_103a")
        target_compile_definitions(fastllm_dp_dsa_verify PRIVATE FASTLLM_DP_DSA_SM103)
    endif()
    if (FASTLLM_NAIVE_SM90_ENABLED)
        target_compile_options(fastllm_dp_dsa_verify PRIVATE "--generate-code=arch=compute_90a,code=sm_90a")
        target_compile_definitions(fastllm_dp_dsa_verify PRIVATE FASTLLM_DP_DSA_SM90)
    endif()
    list(APPEND FASTLLM_NAIVE_FLEX_OBJECTS $<TARGET_OBJECTS:fastllm_dp_dsa_verify>)
    add_library(fastllm_draft_fused OBJECT src/devices/cuda/models/naive-n05-draft-fused.cu
        src/devices/cuda/models/naive-n05-draft-replica.cu)
    set_target_properties(fastllm_draft_fused PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastllm_draft_fused BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_draft/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/devices/cuda"
        "${FASTLLM_CUTLASS_DIR}/include")
    target_compile_options(fastllm_draft_fused PRIVATE
        "--expt-relaxed-constexpr"
        "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
    if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        target_compile_options(fastllm_draft_fused PRIVATE "--generate-code=arch=compute_103a,code=sm_103a")
        target_compile_definitions(fastllm_draft_fused PRIVATE FASTLLM_DRAFT_HAS_SM103)
    endif()
    if (FASTLLM_NAIVE_SM90_ENABLED)
        target_compile_options(fastllm_draft_fused PRIVATE "--generate-code=arch=compute_90a,code=sm_90a")
        target_compile_definitions(fastllm_draft_fused PRIVATE FASTLLM_DRAFT_HAS_SM90)
    endif()
    target_compile_definitions(fastllm_draft_fused PRIVATE
        NAIVERT_SM_COUNT=148 NAIVERT_TP_RANKS=8 NAIVERT_HIDDEN=4096
        NAIVERT_VOCAB_SHARD=19072 NAIVERT_NORM_EPS=1e-05)
    set_property(SOURCE src/devices/multicuda/fastllm-naive-draft-execution.cpp
        src/devices/cuda/models/naive-n05-draft-backend.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DRAFT_FUSED)
    list(APPEND FASTLLM_NAIVE_FLEX_OBJECTS $<TARGET_OBJECTS:fastllm_draft_fused>)
endif()

if (TARGET fastllm_draft_fused OR FASTLLM_CUDA_SM120_SOURCES)
    set_property(SOURCE src/devices/cuda/models/naive-n05-draft-backend.cpp
        src/devices/multicuda/fastllm-custom-allreduce.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_NAIVE_DP_VERIFY)
endif()

if (FASTLLM_GLM53_FLASHINFER_SM120_ENABLED)
    add_library(fastllm_glm53_flashinfer_sm120 OBJECT
        src/devices/cuda/models/glm5-next-dsa-sm120.cu)
    # nvcc's -arch shorthand also emits generic compute_120 PTX, which cannot
    # represent these instructions. Emit only the architecture-specific cubin.
    set_target_properties(fastllm_glm53_flashinfer_sm120 PROPERTIES
        CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
    target_compile_options(fastllm_glm53_flashinfer_sm120 PRIVATE
        "--generate-code=arch=compute_120a,code=sm_120a")
    target_include_directories(fastllm_glm53_flashinfer_sm120 BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_glm53/include")
    set(FASTLLM_GLM53_FLASHINFER_OBJECTS $<TARGET_OBJECTS:fastllm_glm53_flashinfer_sm120>)
endif()

set(FASTLLM_FLASHMLA_ROOT "" CACHE PATH "Optional FlashMLA source checkout (3e081494) with CUTLASS submodule")
if (FASTLLM_DSV41_FLASHINFER_ENABLED AND "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS AND FASTLLM_FLASHMLA_ROOT)
    set(mla_src "${FASTLLM_FLASHMLA_ROOT}/csrc")
    set(mla_inst "${mla_src}/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations")
    option(FASTLLM_FLASHMLA_BF16_EPILOGUE "Enable FastLLM BF16 rounding boundaries in FlashMLA" OFF)
    if (FASTLLM_FLASHMLA_BF16_EPILOGUE)
        # Apply the small numerical adapter only inside the build tree.
        set(mla_rel cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn)
        set(mla_overlay "${CMAKE_CURRENT_BINARY_DIR}/flashmla_bf16")
        set(mla_dir "${mla_overlay}/${mla_rel}")
        set(mla_patch "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashmla_dsv41/bf16-epilogue.patch")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${mla_patch}")
        foreach(f kernel.h kernel.cuh config.h instantiations/v41_h64_prefill_nonorm.cu
                  instantiations/v41_h64_decode_nonorm.cu instantiations/v41fp4_h64_decode_nonorm.cu)
            configure_file("${mla_src}/${mla_rel}/${f}" "${mla_dir}/${f}" COPYONLY)
        endforeach()
        find_package(Git REQUIRED)
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply -p1 "${mla_patch}"
            WORKING_DIRECTORY "${mla_dir}" RESULT_VARIABLE mla_patch_status)
        if (NOT mla_patch_status EQUAL 0)
            message(FATAL_ERROR "FlashMLA BF16 adapter requires checkout 3e081494 and its CUTLASS submodule")
        endif()
        set(mla_inst "${mla_dir}/instantiations")
    endif()
    add_library(fastllm_dsv41_flashmla OBJECT
        src/devices/cuda/models/deepseekv41-flashmla-sm103.cu
        src/devices/cuda/models/deepseekv41-flashmla-launch.cu "${mla_inst}/v41_h64_prefill_nonorm.cu"
        "${mla_inst}/v41_h64_decode_nonorm.cu" "${mla_inst}/v41fp4_h64_decode_nonorm.cu")
    set_target_properties(fastllm_dsv41_flashmla PROPERTIES CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(fastllm_dsv41_flashmla PRIVATE FLASH_MLA_IS_BUILD_ON_CUDA KERUTILS_ENABLE_SM103A)
    target_compile_options(fastllm_dsv41_flashmla PRIVATE
        "--generate-code=arch=compute_103a,code=sm_103a" --use_fast_math --expt-relaxed-constexpr --extended-lambda)
    target_include_directories(fastllm_dsv41_flashmla BEFORE PRIVATE "${mla_src}"
        "${mla_src}/3rdparty/kerutils/include" "${mla_src}/3rdparty/cutlass/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_dsv41/include")
    if (FASTLLM_FLASHMLA_BF16_EPILOGUE)
        target_compile_definitions(fastllm_dsv41_flashmla PRIVATE FASTLLM_FLASHMLA_BF16_EPILOGUE)
        target_include_directories(fastllm_dsv41_flashmla BEFORE PRIVATE "${mla_overlay}")
    endif()
    set_property(SOURCE src/devices/cuda/models/deepseekv41-kernels.cu
        APPEND PROPERTY COMPILE_DEFINITIONS FASTLLM_ENABLE_DSV41_FLASHMLA)
    list(APPEND FASTLLM_DSV41_FLASHINFER_OBJECTS $<TARGET_OBJECTS:fastllm_dsv41_flashmla>)
endif()

if (FASTLLM_DSV41_FLASHINFER_ENABLED)
    set(dsv41_decode_arch_flags "")
    if ("103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS)
        list(APPEND dsv41_decode_arch_flags "--generate-code=arch=compute_103a,code=sm_103a")
    endif()
    if (FASTLLM_DSV41_FLASHINFER_SM12X)
        set(dsv41_sm12x_flags "--generate-code=arch=compute_120a,code=sm_120a"
            "--generate-code=arch=compute_121a,code=sm_121a")
        list(APPEND dsv41_decode_arch_flags ${dsv41_sm12x_flags})
        add_library(fastllm_dsv41_indexer_sm12x OBJECT src/devices/cuda/models/deepseekv41-indexer-sm120.cu)
        set_target_properties(fastllm_dsv41_indexer_sm12x PROPERTIES
            CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
        target_compile_options(fastllm_dsv41_indexer_sm12x PRIVATE ${dsv41_sm12x_flags} "--use_fast_math")
        target_include_directories(fastllm_dsv41_indexer_sm12x BEFORE PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_dsv41/include")
        list(APPEND FASTLLM_DSV41_FLASHINFER_OBJECTS $<TARGET_OBJECTS:fastllm_dsv41_indexer_sm12x>)
    endif()
    add_library(fastllm_dsv41_flashinfer_decode OBJECT src/devices/cuda/models/deepseekv41-flashinfer-sm120.cu)
    set_target_properties(fastllm_dsv41_flashinfer_decode PROPERTIES
        CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
    target_compile_options(fastllm_dsv41_flashinfer_decode PRIVATE ${dsv41_decode_arch_flags} "--use_fast_math")
    target_include_directories(fastllm_dsv41_flashinfer_decode BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_dsv41/include")
    list(APPEND FASTLLM_DSV41_FLASHINFER_OBJECTS $<TARGET_OBJECTS:fastllm_dsv41_flashinfer_decode>)
endif()

# The embedded component follows the framework build; its standalone
# project still exposes separate CUDA/test options. Avoid stale cache values
# when an existing build switches between CPU and CUDA.
set(FASTKV_CUDA OFF)
if(USE_CUDA AND NOT USE_ROCM)
    set(FASTKV_CUDA ON)
endif()
set(FASTKV_TESTS ${UNIT_TEST})
add_subdirectory(fastkv)
# Disk loading also uses dlsym in CPU-only builds and the Python extension.
list(APPEND FASTLLM_LINKED_LIBS ${CMAKE_DL_LIBS} fastkv)

if (PY_API)
    if(POLICY CMP0148)
        cmake_policy(SET CMP0148 NEW)
    endif()
    set(PYBIND third_party/pybind11)
    add_subdirectory(${PYBIND})
    add_compile_definitions(PY_API)
    
    set(Python3_ROOT_DIR "/usr/local/python3.10.6/bin/")
    find_package(Python3 REQUIRED)

    include_directories(third_party/pybind11/include)
    file(GLOB FASTLLM_CXX_HEADERS include/**/*.h)
    add_library(pyfastllm MODULE src/pybinding.cpp ${FASTLLM_LARGE_MODEL_SOURCES} ${FASTLLM_CXX_SOURCES} ${FASTLLM_CXX_HEADERS} ${FASTLLM_CUDA_SOURCES} ${FASTLLM_CUDA_SM120_OBJECTS} ${FASTLLM_CUDA_SM90_OBJECTS} ${FASTLLM_DSA_BLACKWELL_OBJECTS} ${FASTLLM_NAIVE_INDEXER_OBJECTS} ${FASTLLM_MXFP8_LINEAR_OBJECTS} ${FASTLLM_MIMO_EP8_MEGA_OBJECTS} ${FASTLLM_NAIVE_FLEX_OBJECTS} ${FASTLLM_GLM53_FLASHINFER_OBJECTS} ${FASTLLM_DSV41_FLASHINFER_OBJECTS} ${FASTLLM_TFACC_SOURCES} ${FASTLLM_TOPS_SOURCES})
    target_link_libraries(pyfastllm PUBLIC pybind11::module ${FASTLLM_LINKED_LIBS})
    pybind11_extension(pyfastllm)
else()
# Start large model and CUDA units early so smaller jobs can fill their tail.
add_library(fastllm OBJECT
            ${FASTLLM_LARGE_MODEL_SOURCES}
            ${FASTLLM_CUDA_SOURCES}
            ${FASTLLM_CXX_SOURCES}
            ${FASTLLM_TFACC_SOURCES}
            ${FASTLLM_TOPS_SOURCES}
            )
# Compile the core once for executables and the Python shared library.
set_target_properties(fastllm PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(fastllm PUBLIC ${FASTLLM_LINKED_LIBS} ${CMAKE_DL_LIBS})
if (TARGET fastllm_naive_indexer_sm100)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_NAIVE_INDEXER_OBJECTS})
endif()
if (TARGET fastllm_dsa_blackwell)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_DSA_BLACKWELL_OBJECTS})
endif()
if (TARGET fastllm_mxfp8_linear_sm103)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_MXFP8_LINEAR_OBJECTS})
endif()
if (FASTLLM_MIMO_EP8_MEGA_ENABLED)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_MIMO_EP8_MEGA_OBJECTS})
endif()
if (FASTLLM_NAIVE_FLEX_OBJECTS)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_NAIVE_FLEX_OBJECTS})
endif()
option(FASTLLM_DIAGNOSTIC_SYMBOLS "Keep C++ line information for offline diagnostic address symbolization" OFF)
if (FASTLLM_DIAGNOSTIC_SYMBOLS AND NOT MSVC)
    target_compile_options(fastllm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-g1>)
endif()
if (FASTLLM_CUDA_SM90_SOURCES)
    target_link_libraries(fastllm INTERFACE $<TARGET_OBJECTS:fastllm_cuda_sm90>)
endif()
if (FASTLLM_CUDA_SM120_SOURCES)
    # Nested object-library sources are not propagated when an executable
    # links an OBJECT target.  Publish the SM120 objects explicitly so every
    # fastllm consumer gets the implementations referenced by the core code.
    target_link_libraries(
        fastllm INTERFACE $<TARGET_OBJECTS:fastllm_cuda_sm120>)
endif()

if (FASTLLM_GLM53_FLASHINFER_SM120_ENABLED)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_GLM53_FLASHINFER_OBJECTS})
endif()
if (FASTLLM_DSV41_FLASHINFER_ENABLED)
    target_link_libraries(fastllm INTERFACE ${FASTLLM_DSV41_FLASHINFER_OBJECTS})
endif()

add_executable(main main.cpp)
target_link_libraries(main fastllm)

add_executable(quant tools/src/quant.cpp)
target_link_libraries(quant fastllm)

if (FASTLLM_P0_CPU_REGRESSIONS)
    # S02-F05: the zero-CUDA requirement is structural, not a counter reset. This
    # fixture links the real Data/helper implementation, so the target must be
    # configured with -DUSE_CUDA=OFF; the SM75 production package stays in its
    # own build tree. The ELF --wrap tripwires below stay armed in both.
    if (USE_CUDA)
        message(FATAL_ERROR
            "p0SnapshotCopyCpuRegression requires -DUSE_CUDA=OFF so the real "
            "Data fixture contains no CUDA call sites (S02-F05). Build the SM75 "
            "production package in a separate build tree.")
    endif()
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "P0 CPU regression requires the ELF CUDA rejection guard")
    endif()
    enable_testing()
    add_executable(p0RequestResourceLedgerCpu test/basic/p0_request_resource_ledger_cpu.cpp)
    add_executable(p0RequestTeardownCpu test/basic/p0_request_teardown_cpu.cpp)
    target_link_libraries(p0RequestTeardownCpu PRIVATE fastllm)
    foreach(p0_cpu_target p0RequestResourceLedgerCpu p0RequestTeardownCpu)
        target_include_directories(${p0_cpu_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        set_target_properties(${p0_cpu_target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    endforeach()
    add_test(NAME p0_request_resource_ledger_cpu COMMAND p0RequestResourceLedgerCpu)
    add_test(NAME p0_request_teardown_cpu COMMAND p0RequestTeardownCpu)
    set_tests_properties(p0_request_teardown_cpu PROPERTIES TIMEOUT 60
        ENVIRONMENT "CUDA_VISIBLE_DEVICES=;FASTLLM_OBSERVABILITY_MODE=debug")
    add_executable(p0SnapshotCopyCpuRegression
        test/basic/p0_snapshot_copy_cpu_regression.cpp
        test/basic/p0_snapshot_cuda_guard.cpp)
    target_link_libraries(p0SnapshotCopyCpuRegression PRIVATE fastllm)
    set_target_properties(p0SnapshotCopyCpuRegression PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    # Every direct runtime/driver initialization/allocation/launch attempt is
    # counted and rejected before entering CUDA, even in a CUDA-enabled build.
    foreach(p0_guard_symbol cuInit cudaGetDeviceCount cudaGetDevice cudaSetDevice
            cudaGetDeviceProperties cudaGetDeviceProperties_v2 cudaMalloc cudaMallocAsync
            cudaFree cudaHostAlloc cudaHostRegister cudaStreamCreateWithFlags cudaStreamCreateWithPriority
            cudaEventCreateWithFlags cudaMemcpy cudaMemcpyAsync cudaLaunchKernel)
        target_link_libraries(p0SnapshotCopyCpuRegression PRIVATE "-Wl,--wrap=${p0_guard_symbol}")
    endforeach()
    add_test(NAME p0_snapshot_copy_cpu COMMAND p0SnapshotCopyCpuRegression)
    set_tests_properties(p0_snapshot_copy_cpu PROPERTIES TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
endif()

if (UNIT_TEST)
    enable_testing()
    add_executable(parallel_topology_test test/basic/test_parallel_topology.cpp)
    target_include_directories(parallel_topology_test PRIVATE include)
    add_test(NAME parallel_topology COMMAND parallel_topology_test)
    add_executable(hy4_gguf_wire_test test/basic/test_hy4_gguf_wire.cpp)
    target_link_libraries(hy4_gguf_wire_test PRIVATE fastllm)
    add_test(NAME hy4_gguf_wire COMMAND hy4_gguf_wire_test)
    set_tests_properties(hy4_gguf_wire PROPERTIES PASS_REGULAR_EXPRESSION "PASS: HY4 scalar E4M3")
    add_executable(weight_source_test test/basic/test_weight_source.cpp)
    target_link_libraries(weight_source_test PRIVATE fastllm)
    add_test(NAME weight_source COMMAND weight_source_test)
    set_tests_properties(weight_source PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: compound weight sources and common row concatenation")

    add_executable(projection_quantization_test test/basic/test_projection_quantization.cpp)
    target_link_libraries(projection_quantization_test PRIVATE fastllm)
    add_test(NAME projection_quantization COMMAND projection_quantization_test)
    set_tests_properties(projection_quantization PROPERTIES
        PASS_REGULAR_EXPRESSION "Projection quantization passed")

    add_executable(exl3_test test/basic/test_exl3.cpp)
    target_link_libraries(exl3_test PRIVATE fastllm)
    add_test(NAME exl3_cpu COMMAND exl3_test)
    if (USE_CUDA)
        add_executable(cuda_fp32_bias_cache_test test/basic/test_cuda_fp32_bias_cache.cpp)
        target_link_libraries(cuda_fp32_bias_cache_test PRIVATE fastllm)
        target_include_directories(cuda_fp32_bias_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_fp32_bias_cache COMMAND cuda_fp32_bias_cache_test)
        set_tests_properties(cuda_fp32_bias_cache PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        target_include_directories(exl3_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_executable(exl3_moe_test test/basic/test_exl3_moe.cpp)
        target_link_libraries(exl3_moe_test PRIVATE fastllm)
        target_include_directories(exl3_moe_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if (USE_NUMAS AND NOT USE_ROCM AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.7)
            add_executable(exl3_pure_cache_test test/basic/test_exl3_pure_cache.cpp)
            target_link_libraries(exl3_pure_cache_test PRIVATE fastllm)
            target_include_directories(exl3_pure_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME exl3_pure_cache COMMAND exl3_pure_cache_test)
            set_tests_properties(exl3_pure_cache PROPERTIES LABELS "cuda;moe" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()
        if (NOT USE_ROCM AND NOT CUDA_NO_TENSOR_CORE)
            add_executable(exl3_maya_streams_test test/basic/test_exl3_maya_streams.cpp)
            target_include_directories(exl3_maya_streams_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_link_libraries(exl3_maya_streams_test PRIVATE fastllm)
            add_test(NAME exl3_maya_streams_cuda COMMAND exl3_maya_streams_test)
            set_tests_properties(exl3_maya_streams_cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endif()
        add_test(NAME exl3_moe_cuda COMMAND exl3_moe_test)
        set_tests_properties(exl3_moe_cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_test(NAME exl3_cuda COMMAND exl3_test --cuda)
        set_tests_properties(exl3_cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()
    add_executable(recurrent_prefix_cache_test test/basic/test_recurrent_prefix_cache.cpp)
    target_include_directories(recurrent_prefix_cache_test PRIVATE include)
    add_test(NAME recurrent_prefix_cache COMMAND recurrent_prefix_cache_test)
    find_package(Threads REQUIRED)
    add_executable(alive_thread_pool_test test/basic/test_alive_thread_pool.cpp)
    target_include_directories(alive_thread_pool_test PRIVATE include)
    target_link_libraries(alive_thread_pool_test PRIVATE Threads::Threads)
    add_test(NAME alive_thread_pool COMMAND alive_thread_pool_test)
    set_tests_properties(alive_thread_pool PROPERTIES TIMEOUT 30)
    add_executable(response_output_batch_test test/basic/test_response_output_batch.cpp)
    target_link_libraries(response_output_batch_test PRIVATE fastllm)
    add_test(NAME response_output_batch COMMAND response_output_batch_test)
    set_tests_properties(response_output_batch PROPERTIES TIMEOUT 30)

    add_executable(response_statistics_test test/basic/test_response_statistics.cpp)
    target_link_libraries(response_statistics_test PRIVATE fastllm)
    add_test(NAME response_statistics COMMAND response_statistics_test)
    set_tests_properties(response_statistics PROPERTIES TIMEOUT 30)
    add_executable(toolcall_constraint_cache_test test/basic/test_toolcall_constraint_cache.cpp)
    target_link_libraries(toolcall_constraint_cache_test PRIVATE fastllm)
    add_test(NAME toolcall_constraint_cache COMMAND toolcall_constraint_cache_test)
    set_tests_properties(toolcall_constraint_cache PROPERTIES TIMEOUT 30)
    add_executable(decode_pipeline_test test/basic/test_decode_pipeline.cpp)
    target_link_libraries(decode_pipeline_test PRIVATE fastllm)
    add_test(NAME decode_pipeline COMMAND decode_pipeline_test)
    set_tests_properties(decode_pipeline PROPERTIES TIMEOUT 30)
    add_executable(decode_graph_batch_test test/basic/test_decode_graph_batch.cpp)
    target_link_libraries(decode_graph_batch_test PRIVATE Threads::Threads)
    add_test(NAME decode_graph_batch COMMAND decode_graph_batch_test)
    add_executable(moe_expert_partition_test test/basic/test_moe_expert_partition.cpp)
    target_include_directories(moe_expert_partition_test PRIVATE src)
    add_test(NAME moe_expert_partition COMMAND moe_expert_partition_test)
    function(fastllm_add_checked_test name target pass_regex timeout)
        add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=$<TARGET_FILE:${target}>"
            "-DTEST_PASS_REGEX=${pass_regex}" "-DTEST_TIMEOUT=${timeout}"
            "-DTEST_ARGUMENTS=${ARGN}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/test/basic/run_checked_test.cmake")
        math(EXPR outer_timeout "${timeout} + 10")
        set_tests_properties(${name} PROPERTIES TIMEOUT ${outer_timeout}
            SKIP_REGULAR_EXPRESSION "FASTLLM_TEST_SKIP_NO_DEVICE")
    endfunction()
    add_executable(naive_moe_dispatch_test tests/naive_moe_dispatch_test.cpp)
    target_include_directories(naive_moe_dispatch_test PRIVATE include)
    fastllm_add_checked_test(naive_moe_dispatch naive_moe_dispatch_test "POLICY_PASS 384 combinations" 30)
    add_executable(deepseekV41StubKVRegression test/ops/deepseekV41StubKVRegression.cpp)
    target_link_libraries(deepseekV41StubKVRegression PRIVATE fastllm)
    fastllm_add_checked_test(deepseekV41StubKV deepseekV41StubKVRegression "PASS [0-9]+ scheduler stub states" 60)

    # T0 prefix-cache ownership/ledger regressions.  These tests do not start
    # a model or require a GPU; keep them in the normal unit-test graph so the
    # recycle/adoption contracts cannot silently drift out of CI.
    find_package(Threads REQUIRED)
    add_executable(prefix_cache_page_ledger_test
        test/basic/test_prefix_cache_page_ledger.cpp)
    target_include_directories(prefix_cache_page_ledger_test PRIVATE include)
    target_link_libraries(prefix_cache_page_ledger_test PRIVATE Threads::Threads)
    add_test(NAME prefix_cache_page_ledger COMMAND prefix_cache_page_ledger_test)

    add_executable(paged_cache_deferred_recycle_test
        test/basic/test_paged_cache_deferred_recycle.cpp)
    target_link_libraries(paged_cache_deferred_recycle_test PRIVATE fastllm)
    add_test(NAME paged_cache_deferred_recycle COMMAND paged_cache_deferred_recycle_test)

    add_executable(kvmem_pages_test test/basic/test_kvmem_pages.cpp src/kvmem.cpp)
    if(UNIX)
        add_executable(pd_state_test test/basic/test_pd_state.cpp)
        target_link_libraries(pd_state_test PRIVATE fastllm_tools fastkv)
        fastllm_add_checked_test(pd_state pd_state_test "PASS PD" 30)
    endif()
    target_include_directories(kvmem_pages_test PRIVATE include)
    set_target_properties(kvmem_pages_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    fastllm_add_checked_test(kvmem_pages kvmem_pages_test "KVMem page tests passed" 60)
    add_executable(qwen35_mtp_shortlist_test test/basic/test_qwen35_mtp_shortlist.cpp)
    target_include_directories(qwen35_mtp_shortlist_test PRIVATE include)
    set_target_properties(qwen35_mtp_shortlist_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    fastllm_add_checked_test(qwen35_mtp_shortlist qwen35_mtp_shortlist_test "PASS" 60)
    if (USE_CUDA AND NOT USE_ROCM)
        # Standalone infrastructure test: no model weights or full-library build.
        add_executable(cuda_kvmem_sparse_test test/basic/test_cuda_kvmem_sparse.cu
            src/devices/cuda/fastllm-kvmem-sparse.cu)
        target_include_directories(cuda_kvmem_sparse_test PRIVATE include src/devices/cuda/models)
        set_target_properties(cuda_kvmem_sparse_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_kvmem_sparse cuda_kvmem_sparse_test "PASS KVMem sparse" 300)
        set_tests_properties(cuda_kvmem_sparse PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        add_executable(cuda_kvmem_test test/basic/test_cuda_kvmem.cu)
        target_link_libraries(cuda_kvmem_test PRIVATE fastllm)
        set_target_properties(cuda_kvmem_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_kvmem cuda_kvmem_test "PASS KVMem all cases" 180)
        set_tests_properties(cuda_kvmem PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        add_executable(cuda_gguf_iq_r4_test test/basic/test_cuda_gguf_iq_r4.cu)
        target_link_libraries(cuda_gguf_iq_r4_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_iq_r4_test PRIVATE src/devices/cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_iq_r4 cuda_gguf_iq_r4_test "PASS: IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS R4 CUDA" 60)
        set_tests_properties(cuda_gguf_iq_r4 PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_moe_cache_test test/basic/test_cuda_gguf_moe_cache.cu)
        target_include_directories(cuda_gguf_moe_cache_test PRIVATE include/devices/cuda third_party/gguf ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_gguf_moe_cache_test PRIVATE fastllm)
        fastllm_add_checked_test(cuda_gguf_moe_cache cuda_gguf_moe_cache_test "PASS: generic GGUF CUDA expert cache" 300)
        set_tests_properties(cuda_gguf_moe_cache PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_split_upload cuda_gguf_moe_cache_test "PASS: GGUF split upload dependencies" 120 --split-upload)
        set_tests_properties(cuda_gguf_moe_split_upload PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_reuse_input cuda_gguf_moe_cache_test "PASS: GGUF input quantization reuse" 60 --reuse-input)
        set_tests_properties(cuda_gguf_moe_reuse_input PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_subwarp cuda_gguf_moe_cache_test "PASS: exact subwarp" 180 --subwarp)
        set_tests_properties(cuda_gguf_moe_subwarp PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        add_executable(cuda_gguf_prefill_dequant_test test/basic/test_cuda_gguf_prefill_dequant.cpp)
        target_link_libraries(cuda_gguf_prefill_dequant_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_prefill_dequant_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_prefill_dequant cuda_gguf_prefill_dequant_test
            "PASS: bounded GGUF prefill dequant" 180)
        set_tests_properties(cuda_gguf_prefill_dequant PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        fastllm_add_checked_test(cuda_gguf_moe_routed_batch cuda_gguf_moe_cache_test "PASS: routed GGUF batch" 300 --routed-batch)
        set_tests_properties(cuda_gguf_moe_routed_batch PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_numa_layout cuda_gguf_moe_cache_test "PASS: direct NUMA GGUF layout" 300 --numa-layout)
        set_tests_properties(cuda_gguf_moe_numa_layout PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_compact cuda_gguf_moe_cache_test "PASS: compact heterogeneous GGUF cache" 60 --compact)
        set_tests_properties(cuda_gguf_moe_compact PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_mmq cuda_gguf_moe_cache_test "PASS: FP32 GGUF MMQ and Linear dispatch" 60 --mmq)
        set_tests_properties(cuda_gguf_mmq PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_grouped cuda_gguf_moe_cache_test "PASS: grouped GGUF expert prefill" 600 --grouped)
        set_tests_properties(cuda_gguf_moe_grouped PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_gguf_moe_host cuda_gguf_moe_cache_test "PASS: streamed GGUF prefill" 600 --host)
        set_tests_properties(cuda_gguf_moe_host PROPERTIES LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
        if (USE_NUMAS)
            fastllm_add_checked_test(cuda_gguf_moe_native_prefill cuda_gguf_moe_cache_test "PASS: native cached GGUF prefill" 120 --host-native-cache)
            set_tests_properties(cuda_gguf_moe_native_prefill PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_shared_weights cuda_gguf_moe_cache_test "PASS: shared GGUF weights" 300 --shared-weights)
            set_tests_properties(cuda_gguf_moe_shared_weights PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_hybrid cuda_gguf_moe_cache_test "PASS: GGUF CPU/GPU hybrid expert decode" 300 --hybrid)
            set_tests_properties(cuda_gguf_moe_hybrid PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_hybrid_single cuda_gguf_moe_cache_test "PASS: single-GPU GGUF CPU/GPU hybrid expert decode" 300 --hybrid-single)
            set_tests_properties(cuda_gguf_moe_hybrid_single PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_verify_dynamic cuda_gguf_moe_cache_test "PASS: dynamic verify" 300 --verify-dynamic)
            set_tests_properties(cuda_gguf_moe_verify_dynamic PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_parallel_dynamic cuda_gguf_moe_cache_test "PASS: parallel dynamic" 300 --parallel-dynamic)
            set_tests_properties(cuda_gguf_moe_parallel_dynamic PROPERTIES LABELS "cuda;gguf;moe;numa;multigpu" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_frequency cuda_gguf_moe_cache_test "PASS: frequency admission" 300 --frequency)
            set_tests_properties(cuda_gguf_moe_frequency PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_gguf_moe_no_cache cuda_gguf_moe_cache_test "PASS: zero resident slots/bytes" 300 --no-cache)
            fastllm_add_checked_test(cuda_gguf_moe_pipeline cuda_gguf_moe_cache_test "PASS: pipelined expert DMA/compute" 300 --pipeline)
            set_tests_properties(cuda_gguf_moe_no_cache cuda_gguf_moe_pipeline PROPERTIES LABELS "cuda;gguf;moe;numa" RUN_SERIAL TRUE)
        endif()
        add_executable(cuda_gguf_tp_shards_test test/basic/test_cuda_gguf_moe_cache.cu)
        target_compile_definitions(cuda_gguf_tp_shards_test PRIVATE FASTLLM_GGUF_TP_SHARD_TEST=1)
        target_include_directories(cuda_gguf_tp_shards_test PRIVATE include/devices/cuda third_party/gguf ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_gguf_tp_shards_test PRIVATE fastllm)
        fastllm_add_checked_test(cuda_gguf_tp_shards cuda_gguf_tp_shards_test "PASS: packed GGUF TP shards" 300)
        set_tests_properties(cuda_gguf_tp_shards PROPERTIES LABELS "cuda;gguf;tp" RUN_SERIAL TRUE)
        add_executable(cuda_tp2_reduce_test test/basic/test_cuda_tp2_reduce.cu)
        target_include_directories(cuda_tp2_reduce_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_tp2_reduce_test PRIVATE fastllm)
        fastllm_add_checked_test(cuda_tp2_reduce cuda_tp2_reduce_test "PASS: TP2 in-place peer sum" 60)
        set_tests_properties(cuda_tp2_reduce PROPERTIES LABELS "cuda;tp" RUN_SERIAL TRUE)
        add_executable(cuda_data_device_test test/basic/test_cuda_data_device.cu)
        target_include_directories(cuda_data_device_test PRIVATE include/devices/cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_data_device_test PRIVATE fastllm)
        fastllm_add_checked_test(cuda_data_device cuda_data_device_test "PASS: source-device CPU read and CopyFrom" 60)
        set_tests_properties(cuda_data_device PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        add_executable(cuda_gguf_q4_short_test test/basic/test_cuda_gguf_q4_short.cu)
        target_link_libraries(cuda_gguf_q4_short_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_q4_short_test PRIVATE src/devices/cuda src/devices/cuda/gguf_mmq ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_q4_short cuda_gguf_q4_short_test "PASS: Q4_K short GEMV" 60)
        set_tests_properties(cuda_gguf_q4_short PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)

        add_executable(cuda_gguf_q3_k_test test/basic/test_cuda_gguf_q3_k.cu)
        target_link_libraries(cuda_gguf_q3_k_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_q3_k_test PRIVATE src/devices/cuda src/devices/cuda/gguf_mmq ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_q3_k cuda_gguf_q3_k_test "PASS: Q3_K CUDA GEMV CPU reference" 60)
        set_tests_properties(cuda_gguf_q3_k PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)

        add_executable(cuda_gguf_mmq_alignment_test test/basic/test_cuda_gguf_mmq_alignment.cu)
        target_link_libraries(cuda_gguf_mmq_alignment_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_mmq_alignment_test PRIVATE include/devices/cuda third_party/gguf ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_mmq_alignment cuda_gguf_mmq_alignment_test "PASS: GGUF MMQ K alignment" 60)
        set_tests_properties(cuda_gguf_mmq_alignment PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)
        add_executable(cuda_gguf_q6_k_test test/basic/test_cuda_gguf_q6_k.cu)
        target_link_libraries(cuda_gguf_q6_k_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_q6_k_test PRIVATE src/devices/cuda src/devices/cuda/gguf_mmq ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_q6_k cuda_gguf_q6_k_test "PASS: Q6_K legacy bits, CPU reference" 60)
        set_tests_properties(cuda_gguf_q6_k PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)
        add_executable(cuda_gguf_q2_0_test test/basic/test_cuda_gguf_q2_0.cu)
        target_link_libraries(cuda_gguf_q2_0_test PRIVATE fastllm)
        target_include_directories(cuda_gguf_q2_0_test PRIVATE src/devices/cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_gguf_q2_0 cuda_gguf_q2_0_test "PASS: Q2_0 CPU decoding/dot and CUDA" 60)
        set_tests_properties(cuda_gguf_q2_0 PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(qwen35_dflash_shortlist_test test/basic/test_qwen35_dflash_shortlist.cpp)
        target_link_libraries(qwen35_dflash_shortlist_test PRIVATE fastllm)
        fastllm_add_checked_test(qwen35_dflash_shortlist qwen35_dflash_shortlist_test "PASS: padded rows excluded" 180)
        set_tests_properties(qwen35_dflash_shortlist PROPERTIES LABELS cuda RUN_SERIAL TRUE)
    endif()
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
        add_executable(cpu_isa_compat_test test/basic/test_cpu_isa_compat.cpp)
        target_link_libraries(cpu_isa_compat_test PRIVATE fastllm)
        add_test(NAME cpu_isa_compat COMMAND cpu_isa_compat_test)

        add_executable(cpu_gguf_iq_native_test test/basic/test_cpu_gguf_iq_native.cpp)
        target_link_libraries(cpu_gguf_iq_native_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq_native cpu_gguf_iq_native_test "PASS: IQ3_S/IQ4_XS CPU" 60)

        add_executable(cpu_gguf_iq4_nl_test test/basic/test_cpu_gguf_iq4_nl.cpp)
        target_link_libraries(cpu_gguf_iq4_nl_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq4_nl cpu_gguf_iq4_nl_test "PASS: IQ4_NL multi-row CPU" 60)
        add_executable(cpu_gguf_q2_0_test test/basic/test_cpu_gguf_q2_0.cpp)
        target_link_libraries(cpu_gguf_q2_0_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_q2_0 cpu_gguf_q2_0_test "PASS: Q2_0 prepared-input CPU" 60)
        add_executable(cpu_gguf_iq1_s_test test/basic/test_cpu_gguf_iq1_s.cpp)
        target_link_libraries(cpu_gguf_iq1_s_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq1_s cpu_gguf_iq1_s_test "PASS: IQ1_S AVX2" 60)
        add_executable(cpu_gguf_iq1_m_test test/basic/test_cpu_gguf_iq1_m.cpp)
        target_link_libraries(cpu_gguf_iq1_m_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq1_m cpu_gguf_iq1_m_test "PASS: IQ1_M AVX2" 60)
        add_executable(cpu_gguf_iq2_s_test test/basic/test_cpu_gguf_iq2_s.cpp)
        target_link_libraries(cpu_gguf_iq2_s_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq2_s cpu_gguf_iq2_s_test "PASS: IQ2_S native-layout CPU" 60)
        add_executable(cpu_gguf_iq3_s_test test/basic/test_cpu_gguf_iq3_s.cpp)
        target_link_libraries(cpu_gguf_iq3_s_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq3_s cpu_gguf_iq3_s_test "PASS: IQ3_S native-layout CPU" 120)
        add_executable(cpu_gguf_iq4_xs_native_test test/basic/test_cpu_gguf_iq4_xs_native.cpp)
        target_link_libraries(cpu_gguf_iq4_xs_native_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq4_xs_native cpu_gguf_iq4_xs_native_test "PASS: IQ4_XS native-layout CPU" 120)
        add_executable(cpu_gguf_repack_test test/basic/test_cpu_gguf_repack.cpp)
        target_link_libraries(cpu_gguf_repack_test PRIVATE fastllm)
        add_test(NAME cpu_gguf_repack COMMAND cpu_gguf_repack_test)
        set_tests_properties(cpu_gguf_repack PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)

        add_executable(cpu_swiglu_q8_0_test test/basic/test_cpu_swiglu_q8_0.cpp)
        target_link_libraries(cpu_swiglu_q8_0_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_swiglu_q8_0 cpu_swiglu_q8_0_test "PASS: fused Q8_0 SwiGLU" 60)
        if (USE_NUMAS)
            add_executable(cpu_gguf_moe_decode_test test/basic/test_cpu_gguf_moe_decode.cpp)
            target_link_libraries(cpu_gguf_moe_decode_test PRIVATE fastllm)
            fastllm_add_checked_test(cpu_gguf_moe_decode cpu_gguf_moe_decode_test "PASS: GGUF CPU decode slices" 120)
            set_tests_properties(cpu_gguf_moe_decode PROPERTIES ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4")
            set_tests_properties(cpu_gguf_moe_decode PROPERTIES LABELS "cpu;gguf;moe;numa")
        endif()
    endif()

    add_executable(execution_mode_test test/basic/test_execution_mode.cpp)
    target_include_directories(execution_mode_test PRIVATE include)
    fastllm_add_checked_test(execution_mode execution_mode_test "ALL_PASS" 60)

    if (UNIX)
        add_executable(autotune_capture_test test/basic/test_autotune_capture.cpp)
        target_link_libraries(autotune_capture_test PRIVATE fastllm)
        target_include_directories(autotune_capture_test PRIVATE third_party/json11)
        fastllm_add_checked_test(autotune_capture autotune_capture_test "PASS: bounded opt-in autotune capture" 60)
    endif()

    if (NOT USE_ROCM)
        # Mock the CUDA boundary so hybrid lifetime contracts also run without a GPU.
        add_executable(hybrid_moe_test test/basic/test_hybrid_moe.cpp src/utils/hybrid_moe.cpp)
        target_include_directories(hybrid_moe_test PRIVATE include)
        target_compile_definitions(hybrid_moe_test PRIVATE USE_CUDA)
        set_target_properties(hybrid_moe_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(hybrid_moe hybrid_moe_test "ALL_PASS" 60)
    endif()

    add_executable(hy4_flash_placement_test test/basic/test_hy4_flash_placement.cpp)
    target_link_libraries(hy4_flash_placement_test PRIVATE fastllm)
    fastllm_add_checked_test(hy4_flash_placement hy4_flash_placement_test "ALL_PASS" 60)

    add_executable(moe_decode_policy_test test/basic/test_moe_decode_policy.cpp)
    target_include_directories(moe_decode_policy_test PRIVATE include)
    set_target_properties(moe_decode_policy_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    fastllm_add_checked_test(moe_decode_policy moe_decode_policy_test "ALL_PASS" 60)

    add_executable(v41_pipeline_graph_keys_test test/basic/test_v41_pipeline_graph_keys.cpp)
    target_include_directories(v41_pipeline_graph_keys_test PRIVATE include)
    set_target_properties(v41_pipeline_graph_keys_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    fastllm_add_checked_test(v41_pipeline_graph_keys v41_pipeline_graph_keys_test
        "PASS: [0-9]+ independent PP graph layouts" 60)

    add_executable(v41_dspark_tail_test test/basic/test_v41_dspark_tail.cpp)
    target_link_libraries(v41_dspark_tail_test PRIVATE fastllm)
    fastllm_add_checked_test(v41_dspark_tail v41_dspark_tail_test
        "PASS: [0-9]+ DSpark tail prefixes" 60)

    add_executable(cpu_moe_cache_layout_test test/basic/test_cpu_moe_cache_layout.cpp)
    target_include_directories(cpu_moe_cache_layout_test PRIVATE include)
    fastllm_add_checked_test(cpu_moe_cache_layout cpu_moe_cache_layout_test "PASS: cache size classes" 60)

    add_executable(cpu_cuda_embedding_policy_test test/basic/test_cpu_cuda_embedding_policy.cpp)
    target_link_libraries(cpu_cuda_embedding_policy_test PRIVATE fastllm)
    foreach(graph_default 0 1)
        add_test(NAME cpu_cuda_embedding_policy_${graph_default}
                 COMMAND cpu_cuda_embedding_policy_test ${graph_default})
        set_tests_properties(cpu_cuda_embedding_policy_${graph_default} PROPERTIES
            ENVIRONMENT "FASTLLM_CUDA_GRAPH=${graph_default}"
            PASS_REGULAR_EXPRESSION "PASS: explicit CUDA embedding policy"
            TIMEOUT 60)
    endforeach()

    add_executable(device_operator_lifetime_test test/basic/test_device_operator_lifetime.cpp)
    target_link_libraries(device_operator_lifetime_test PRIVATE fastllm)
    add_test(NAME device_operator_lifetime COMMAND device_operator_lifetime_test)

    if (NOT WIN32)
        add_executable(glm5_next_gguf_test test/basic/test_glm5_next_gguf.cpp)
        target_link_libraries(glm5_next_gguf_test PRIVATE fastllm)
        fastllm_add_checked_test(glm5_next_gguf glm5_next_gguf_test "PASS: GLM-5.3 GGUF" 60)
        if (USE_CUDA)
            fastllm_add_checked_test(glm5_next_gguf_tp_load glm5_next_gguf_test
                "PASS: GLM-5.3 GGUF streaming TP" 60 "--tp-load")
            set_tests_properties(glm5_next_gguf_tp_load PROPERTIES LABELS "cuda;gguf;tp" RUN_SERIAL TRUE)
            fastllm_add_checked_test(glm5_next_gguf_prefill_formats glm5_next_gguf_test
                "PASS GGUF NUMA prefill CUDA format dispatch" 60 "--prefill-formats")
            set_tests_properties(glm5_next_gguf_prefill_formats PROPERTIES LABELS "cuda;gguf")
            fastllm_add_checked_test(glm5_next_gguf_exact_linear glm5_next_gguf_test
                "PASS GGUF exact verifier linear" 60 "--exact-linear")
            set_tests_properties(glm5_next_gguf_exact_linear PROPERTIES LABELS "cuda;gguf;mtp" RUN_SERIAL TRUE)
        endif()

        add_executable(cpu_gguf_iq4_xs_test test/basic/test_cpu_gguf_iq4_xs.cpp)
        target_link_libraries(cpu_gguf_iq4_xs_test PRIVATE fastllm)
        fastllm_add_checked_test(cpu_gguf_iq4_xs cpu_gguf_iq4_xs_test "PASS: IQ4_XS BF16 direct GEMV" 60)
        if (USE_NUMAS)
            add_executable(numas_gguf_fallback_test test/basic/test_numas_gguf_fallback.cpp)
            target_link_libraries(numas_gguf_fallback_test PRIVATE fastllm)
            fastllm_add_checked_test(numas_gguf_fallback numas_gguf_fallback_test "PASS: NUMA IQ4_XS" 60)
            set_tests_properties(numas_gguf_fallback PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4")
        endif()

        add_executable(gguf_direct_merge_test test/basic/test_gguf_direct_merge.cpp)
        target_link_libraries(gguf_direct_merge_test PRIVATE fastllm)
        fastllm_add_checked_test(gguf_direct_merge gguf_direct_merge_test
            "PASS: generic GGUF direct merge" 60)

        add_executable(qwen4_gguf_test test/basic/test_qwen4_gguf.cpp)
        target_link_libraries(qwen4_gguf_test PRIVATE fastllm)
        fastllm_add_checked_test(qwen4_gguf qwen4_gguf_test "PASS: Qwen4 three-shard GGUF" 60)
        fastllm_add_checked_test(qwen4_basalt qwen4_gguf_test
            "PASS: Qwen4 Basalt tensor offsets and expert scales" 60 --basalt)
        add_executable(disk_embedding_reader_test test/basic/test_disk_embedding_reader.cpp)
        target_link_libraries(disk_embedding_reader_test PRIVATE fastllm)
        fastllm_add_checked_test(disk_embedding_reader disk_embedding_reader_test
            "PASS disk embedding reader" 60)
        add_executable(deepseek_v41_disk_engram_test test/basic/test_deepseek_v41_disk_engram.cpp)
        target_link_libraries(deepseek_v41_disk_engram_test PRIVATE fastllm)
        fastllm_add_checked_test(deepseek_v41_disk_engram deepseek_v41_disk_engram_test
            "PASS: V4.1 disk Engram decode and prefill" 60)
        if (USE_CUDA AND NOT USE_ROCM)
            fastllm_add_checked_test(qwen4_qsa_causal_mask qwen4_gguf_test
                "PASS: Qwen4 explicit and implicit causal QSA masks match" 120 --qsa-causal-mask)
            set_tests_properties(qwen4_qsa_causal_mask PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
            fastllm_add_checked_test(qwen4_draft_vocab qwen4_gguf_test
                "PASS: draft vocabulary format=" 60 --draft-vocab)
            set_tests_properties(qwen4_draft_vocab PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
            fastllm_add_checked_test(qwen4_remote_moe qwen4_gguf_test
                "PASS: Qwen4 remote GPU-plan graph" 120 --remote-moe)
            set_tests_properties(qwen4_remote_moe PROPERTIES LABELS "cuda;hybrid;multi-gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
            fastllm_add_checked_test(qwen4_ple_graph qwen4_gguf_test
                "PASS: PLE full graph" 120 --ple-graph)
            fastllm_add_checked_test(qwen4_attention_graph qwen4_gguf_test
                "PASS: dense/sparse attention graph math" 120 --attention-graph)
            set_tests_properties(qwen4_ple_graph qwen4_attention_graph PROPERTIES
                LABELS "cuda;gguf" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
            fastllm_add_checked_test(qwen4_graph_slot_reset qwen4_gguf_test
                "PASS: Qwen4 graph slot resets history" 60 --graph-slot-reset)
            set_tests_properties(qwen4_graph_slot_reset PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
            fastllm_add_checked_test(qwen4_gguf_tp_load qwen4_gguf_test
                "PASS: Qwen4 streaming TP expert load" 60 --tp-load)
            set_tests_properties(qwen4_gguf_tp_load PROPERTIES LABELS "cuda;gguf;tp" RUN_SERIAL TRUE)
            fastllm_add_checked_test(qwen4_gguf_hybrid_load qwen4_gguf_test
                "PASS: Qwen4 hybrid backbone load" 60 --hybrid-load)
            set_tests_properties(qwen4_gguf_hybrid_load PROPERTIES LABELS "cuda;gguf;hybrid"
                RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        endif()

        if (USE_NUMAS)
            add_executable(disk_glm5_cache_test test/basic/test_disk_glm5_cache.cpp)
            target_link_libraries(disk_glm5_cache_test PRIVATE fastllm)
            fastllm_add_checked_test(disk_glm5_cache disk_glm5_cache_test "PASS: disk GLM compact frequency cache" 120)
            if (USE_CUDA AND NOT USE_ROCM)
                fastllm_add_checked_test(disk_glm5_cache_cuda disk_glm5_cache_test "PASS: disk GLM compact frequency cache" 120 1)
                fastllm_add_checked_test(disk_glm5_cache_dual disk_glm5_cache_test "PASS: disk GLM compact frequency cache" 120 2)
                set_tests_properties(disk_glm5_cache_cuda disk_glm5_cache_dual PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            endif()
        endif()

        add_executable(disk_weight_buffer_pool_test test/basic/test_disk_weight_buffer_pool.cpp)
        target_include_directories(disk_weight_buffer_pool_test PRIVATE src)
        target_link_libraries(disk_weight_buffer_pool_test PRIVATE Threads::Threads)
        fastllm_add_checked_test(disk_weight_buffer_pool disk_weight_buffer_pool_test "PASS: disk mapped buffer" 60)
        add_executable(disk_moe_replacement_cost_test test/basic/test_disk_moe_replacement_cost.cpp)
        target_include_directories(disk_moe_replacement_cost_test PRIVATE src)
        fastllm_add_checked_test(disk_moe_replacement_cost disk_moe_replacement_cost_test "PASS: disk replacement" 30)
        add_executable(disk_moe_cache_test test/basic/test_disk_moe_cache.cpp)
        target_link_libraries(disk_moe_cache_test PRIVATE fastllm)
        add_test(NAME disk_moe_cache COMMAND disk_moe_cache_test)
        set_tests_properties(disk_moe_cache PROPERTIES TIMEOUT 180)

        add_executable(deepseek_v41_compact_head_test test/basic/test_deepseek_v41_compact_head.cpp)
        target_link_libraries(deepseek_v41_compact_head_test PRIVATE fastllm)
        fastllm_add_checked_test(deepseek_v41_compact_head deepseek_v41_compact_head_test
            "PASS: CPU compact head" 60)

        add_executable(deepseek_v41_disk_shared_test test/basic/test_deepseek_v41_disk_shared.cpp)
        target_link_libraries(deepseek_v41_disk_shared_test PRIVATE fastllm)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if (Python3_Interpreter_FOUND)
            if (USE_CUDA AND NOT USE_ROCM AND CUDA_ARCH MATCHES "12[01]")
                add_test(NAME triton_compiler_cold_cache
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/basic/test_triton_compiler_cold_cache.py)
                set_tests_properties(triton_compiler_cold_cache PROPERTIES
                    LABELS triton SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            endif()
            add_test(NAME deepseek_v41_disk_shared
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/basic/test_deepseek_v41_disk_shared.py
                        $<TARGET_FILE:deepseek_v41_disk_shared_test>)
            set_tests_properties(deepseek_v41_disk_shared PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        endif()
        if (USE_CUDA AND NOT USE_ROCM)
            add_executable(disk_qwen_gguf_cache_test test/basic/test_disk_qwen_gguf_cache.cpp)
            target_link_libraries(disk_qwen_gguf_cache_test PRIVATE fastllm)
            fastllm_add_checked_test(disk_qwen_gguf_cache disk_qwen_gguf_cache_test
                "PASS: disk Qwen GGUF cache" 180)
            set_tests_properties(disk_qwen_gguf_cache PROPERTIES LABELS "cuda;disk;gguf" RUN_SERIAL TRUE
                ENVIRONMENT "FT_GPU_PREFILL=1;FASTLLM_DISK_DIRECT_IO=1")
            if (USE_NUMAS)
                add_executable(disk_glm5_gguf_cache_test test/basic/test_disk_glm5_gguf_cache.cpp)
                target_link_libraries(disk_glm5_gguf_cache_test PRIVATE fastllm)
                fastllm_add_checked_test(disk_glm5_gguf_cache disk_glm5_gguf_cache_test "PASS: disk GLM GGUF cache" 120)
                set_tests_properties(disk_glm5_gguf_cache PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE
                    ENVIRONMENT "FT_NUMAS=1;FT_THREADS=8;FT_GPU_PREFILL=1;FASTLLM_DISK_DIRECT_IO=1")
            endif()
            add_executable(disk_v41_gguf_cache_test test/basic/test_disk_v41_gguf_cache.cpp)
            target_link_libraries(disk_v41_gguf_cache_test PRIVATE fastllm)
            target_include_directories(disk_v41_gguf_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cuda_v41_gguf_large_prefill disk_v41_gguf_cache_test
                "PASS: large V4.1 streamed prefill" 300 --large-prefill)
            set_tests_properties(cuda_v41_gguf_large_prefill PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE
                ENVIRONMENT "FT_GPU_PREFILL=1;FASTLLM_DISK_DIRECT_IO=1")
            fastllm_add_checked_test(disk_v41_gguf_cache disk_v41_gguf_cache_test
                "PASS: disk V4.1 GGUF cache" 300)
            set_tests_properties(disk_v41_gguf_cache PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE
                ENVIRONMENT "FT_GPU_PREFILL=1;FASTLLM_DISK_DIRECT_IO=1")
            fastllm_add_checked_test(disk_v41_decode_handoff disk_v41_gguf_cache_test
                "PASS: disk decode pinned handoff" 180 --disk-decode-handoff)
            set_tests_properties(disk_v41_decode_handoff PROPERTIES LABELS "cuda;disk" RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_v41_gguf_tuned disk_v41_gguf_cache_test
                "PASS: tuned V4.1 GGUF decode" 360 --tuned)
            set_tests_properties(cuda_v41_gguf_tuned PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)
            if (USE_NUMAS)
                fastllm_add_checked_test(disk_moe_multi_device_graph disk_moe_cache_test
                    "PASS: two-device disk graph replay and cancellation" 180 --multi-device-graph)
                set_tests_properties(disk_moe_multi_device_graph PROPERTIES LABELS "cuda;disk;graph" RUN_SERIAL TRUE)
                foreach(size IN ITEMS full-graph full-graph-large)
                    fastllm_add_checked_test(disk_nvfp4_${size} disk_moe_cache_test
                        "PASS: native NVFP4 disk full graph" 300 --${size})
                    fastllm_add_checked_test(disk_gguf_${size} disk_v41_gguf_cache_test
                        "PASS: disk full graph" 300 --${size})
                    set_tests_properties(disk_nvfp4_${size} disk_gguf_${size}
                        PROPERTIES LABELS "cuda;disk;graph" RUN_SERIAL TRUE)
                endforeach()
                fastllm_add_checked_test(disk_v41_gguf_iq2_batch disk_v41_gguf_cache_test
                    "PASS: IQ2 canonical and NUMA multirow integration" 300 --iq2-batch)
                set_tests_properties(disk_v41_gguf_iq2_batch PROPERTIES LABELS "cuda;gguf;numa" RUN_SERIAL TRUE)
                fastllm_add_checked_test(disk_v41_gguf_shared_resident disk_v41_gguf_cache_test
                    "PASS: nonzero shared expert with resident and mixed GGUF routes" 180 --shared-resident)
                set_tests_properties(disk_v41_gguf_shared_resident PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE)
                fastllm_add_checked_test(cuda_v41_gguf_tuned_hybrid disk_v41_gguf_cache_test
                    "PASS: tuned V4.1 GGUF hybrid" 900 --tuned-hybrid)
                set_tests_properties(cuda_v41_gguf_tuned_hybrid PROPERTIES LABELS "cuda;gguf;numa" RUN_SERIAL TRUE)
            endif()
            add_test(NAME disk_moe_cache_cuda COMMAND disk_moe_cache_test 1)
            add_test(NAME disk_moe_cache_cuda_prefill COMMAND disk_moe_cache_test 1 prefill)
            add_test(NAME disk_moe_cache_cuda_dual COMMAND disk_moe_cache_test 2)
            set_tests_properties(disk_moe_cache_cuda disk_moe_cache_cuda_prefill disk_moe_cache_cuda_dual
                                 PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180)
        endif()
    endif()
    # ---- SSD 持久前缀缓存单测（移植自源仓库）----
    if (OpenSSL_FOUND AND SQLite3_FOUND AND UNIX AND NOT APPLE)
        # 写盘协调器接口与失败合同（P1 先冻结接口；纯头文件，无实现依赖）。
        add_executable(disk_prefix_coordinator_contract_test
            test/basic/test_disk_prefix_coordinator_contract.cpp
            src/utils/disk_prefix_write_coordinator.cpp)
        target_include_directories(disk_prefix_coordinator_contract_test PRIVATE include)
        target_link_libraries(disk_prefix_coordinator_contract_test PRIVATE OpenSSL::Crypto Threads::Threads)
        add_test(NAME disk_prefix_coordinator_contract COMMAND disk_prefix_coordinator_contract_test)
        set_tests_properties(disk_prefix_coordinator_contract PROPERTIES TIMEOUT 60)

        # A-5（2026-10-31）：D2 流水"一张单只搬一次 + 残留清理"的离线判据。
        add_executable(d2_copy_terminal_test
            test/basic/test_d2_copy_terminal.cpp
            src/utils/disk_prefix_write_coordinator.cpp)
        target_include_directories(d2_copy_terminal_test PRIVATE include)
        target_link_libraries(d2_copy_terminal_test PRIVATE OpenSSL::Crypto Threads::Threads)
        add_test(NAME d2_copy_terminal COMMAND d2_copy_terminal_test)
        set_tests_properties(d2_copy_terminal PROPERTIES TIMEOUT 60)

        # v4 存储核心：真实写盘、断电恢复、索引重建、空间回收（纯 CPU）。
        add_executable(disk_prefix_store_test test/basic/test_disk_prefix_store_v4.cpp
            src/utils/disk_prefix_write_coordinator.cpp
            src/utils/disk_prefix_cache.cpp
            src/utils/disk_prefix_v5.cpp
            src/utils/disk_prefix_format_v4.cpp
            src/utils/disk_prefix_storage_config.cpp
            third_party/json11/json11.cpp)
        target_include_directories(disk_prefix_store_test PRIVATE include)
        target_link_libraries(disk_prefix_store_test PRIVATE OpenSSL::Crypto SQLite::SQLite3 Threads::Threads)
        target_compile_definitions(disk_prefix_store_test PRIVATE FASTLLM_DISK_PREFIX_CACHE_TESTING=1)
        add_test(NAME disk_prefix_store COMMAND disk_prefix_store_test)
        set_tests_properties(disk_prefix_store PROPERTIES TIMEOUT 120 ENVIRONMENT FASTLLM_PREFIX_V5=0)

        # §17.1（P1 收口，2026-09-30）HostLimit/预算贴近下限：不卡死、拒绝必须可见、
        # 已受理的最终能完成、计数/内存峰值有界（纯 CPU，无 CUDA/模型/服务）。
        add_executable(disk_prefix_hostlimit_test test/basic/test_disk_prefix_hostlimit.cpp
            src/utils/disk_prefix_write_coordinator.cpp
            src/utils/disk_prefix_cache.cpp
            src/utils/disk_prefix_v5.cpp
            src/utils/disk_prefix_format_v4.cpp
            src/utils/disk_prefix_storage_config.cpp
            third_party/json11/json11.cpp)
        target_include_directories(disk_prefix_hostlimit_test PRIVATE include)
        target_link_libraries(disk_prefix_hostlimit_test PRIVATE OpenSSL::Crypto SQLite::SQLite3 Threads::Threads)
        target_compile_definitions(disk_prefix_hostlimit_test PRIVATE FASTLLM_DISK_PREFIX_CACHE_TESTING=1)
        add_test(NAME disk_prefix_hostlimit COMMAND disk_prefix_hostlimit_test)
        set_tests_properties(disk_prefix_hostlimit PROPERTIES TIMEOUT 180 ENVIRONMENT FASTLLM_PREFIX_V5=0)

        # v4 编解码黄金字节/边界/溢出/重叠测试（纯 CPU，无 CUDA/模型/服务）。
        add_executable(disk_prefix_format_test test/basic/test_disk_prefix_format_v4.cpp
            src/utils/disk_prefix_format_v4.cpp)
        target_include_directories(disk_prefix_format_test PRIVATE include)
        target_link_libraries(disk_prefix_format_test PRIVATE OpenSSL::Crypto Threads::Threads)
        add_test(NAME disk_prefix_format COMMAND disk_prefix_format_test)
        set_tests_properties(disk_prefix_format PROPERTIES TIMEOUT 60)
    endif()
    find_package(Threads REQUIRED)
    add_executable(ncclSubmitRendezvousRegression test/ops/ncclSubmitRendezvousRegression.cpp)
    target_include_directories(ncclSubmitRendezvousRegression PRIVATE include)
    target_link_libraries(ncclSubmitRendezvousRegression PRIVATE Threads::Threads)
    add_test(NAME ncclSubmitRendezvous COMMAND ncclSubmitRendezvousRegression)
    set_tests_properties(ncclSubmitRendezvous PROPERTIES TIMEOUT 30)

    add_executable(optest test/ops/cppOps.cpp)
    target_link_libraries(optest fastllm)
    set_target_properties(optest PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}
    )

    add_executable(testTokenizer test/ops/tokenizerTest.cpp)
    target_link_libraries(testTokenizer fastllm)

    add_executable(qwen4_mtp_weights_test test/basic/test_qwen4_mtp_weights.cpp)
    target_link_libraries(qwen4_mtp_weights_test PRIVATE fastllm)
    add_test(NAME qwen4_mtp_weights COMMAND qwen4_mtp_weights_test)

    add_executable(qwen4_mtp_confidence_test test/basic/test_qwen4_mtp_confidence.cpp)
    target_include_directories(qwen4_mtp_confidence_test PRIVATE include)
    add_test(NAME qwen4_mtp_confidence COMMAND qwen4_mtp_confidence_test)

    add_executable(qwen4_ple_ssd_load_test test/basic/test_qwen4_ple_ssd_load.cpp)
    target_link_libraries(qwen4_ple_ssd_load_test PRIVATE fastllm)
    add_test(NAME qwen4_merged_load_frontier COMMAND qwen4_ple_ssd_load_test --group)
    set_tests_properties(qwen4_merged_load_frontier PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_pipeline_layout_test test/basic/test_qwen4_pipeline_layout.cpp)
    target_include_directories(qwen4_pipeline_layout_test PRIVATE include)
    target_compile_features(qwen4_pipeline_layout_test PRIVATE cxx_std_17)
    target_link_libraries(qwen4_pipeline_layout_test PRIVATE Threads::Threads)
    add_test(NAME qwen4_pipeline_layout COMMAND qwen4_pipeline_layout_test)

    add_executable(qwen4_pipeline_graph_boundary_test test/basic/test_qwen4_pipeline_graph_boundary.cpp)
    target_include_directories(qwen4_pipeline_graph_boundary_test PRIVATE include)
    target_compile_features(qwen4_pipeline_graph_boundary_test PRIVATE cxx_std_17)
    add_test(NAME qwen4_pipeline_graph_boundary COMMAND qwen4_pipeline_graph_boundary_test)
    add_executable(infer_stage_checkpoints_test test/basic/test_qwen4_stage_checkpoints.cpp)
    target_link_libraries(infer_stage_checkpoints_test PRIVATE fastllm_tools)
    if (USE_CUDA)
        target_link_directories(infer_stage_checkpoints_test PRIVATE ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
    endif()
    add_executable(infer_pipeline_boundary_test test/basic/test_qwen4_pipeline_boundary.cpp)
    target_link_libraries(infer_pipeline_boundary_test PRIVATE fastllm_tools)
    if (USE_CUDA)
        target_link_directories(infer_pipeline_boundary_test PRIVATE ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
    endif()

    add_executable(qwen4_shared_embedding_test test/basic/test_qwen4_shared_embedding.cpp)
    target_compile_features(qwen4_shared_embedding_test PRIVATE cxx_std_17)
    target_link_libraries(qwen4_shared_embedding_test PRIVATE fastllm)
    add_test(NAME qwen4_shared_embedding COMMAND qwen4_shared_embedding_test)
    set_tests_properties(qwen4_shared_embedding PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_stage_checkpoints_test test/basic/test_qwen4_stage_checkpoints.cpp)
    target_link_libraries(qwen4_stage_checkpoints_test PRIVATE fastllm)
    add_test(NAME qwen4_stage_checkpoints COMMAND qwen4_stage_checkpoints_test)
    set_tests_properties(qwen4_stage_checkpoints PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_pipeline_boundary_test test/basic/test_qwen4_pipeline_boundary.cpp)
    target_link_libraries(qwen4_pipeline_boundary_test PRIVATE fastllm)
    fastllm_add_checked_test(qwen4_pipeline_boundary qwen4_pipeline_boundary_test
        "PASS real ForwardTarget boundary" 30)
    set_tests_properties(qwen4_pipeline_boundary PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_pipeline_inputs_test test/basic/test_qwen4_pipeline_inputs.cpp)
    target_link_libraries(qwen4_pipeline_inputs_test PRIVATE fastllm)
    fastllm_add_checked_test(qwen4_pipeline_inputs qwen4_pipeline_inputs_test
        "PASS owned MTP candidate inputs" 30)
    set_tests_properties(qwen4_pipeline_inputs PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_stage1_commit_test test/basic/test_qwen4_stage1_commit.cpp)
    target_link_libraries(qwen4_stage1_commit_test PRIVATE fastllm)
    fastllm_add_checked_test(qwen4_stage1_commit qwen4_stage1_commit_test
        "PASS stage 1 rejected suffix" 30)
    set_tests_properties(qwen4_stage1_commit PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_pipeline_warmup_test test/basic/test_qwen4_pipeline_warmup.cpp)
    target_link_libraries(qwen4_pipeline_warmup_test PRIVATE fastllm)
    fastllm_add_checked_test(qwen4_pipeline_warmup qwen4_pipeline_warmup_test
        "PASS PP2 warmup requires executable greedy MTP" 30)
    set_tests_properties(qwen4_pipeline_warmup PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(qwen4_streaming_norm_test test/basic/test_qwen4_streaming_norm.cpp)
    target_link_libraries(qwen4_streaming_norm_test PRIVATE fastllm)
    fastllm_add_checked_test(qwen4_streaming_norm qwen4_streaming_norm_test
        "PASS streamed MTP/PLE norm values" 30)
    set_tests_properties(qwen4_streaming_norm PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

    add_executable(streaming_load_budget_test test/basic/test_streaming_load_budget.cpp)
    target_include_directories(streaming_load_budget_test PRIVATE include)
    target_compile_features(streaming_load_budget_test PRIVATE cxx_std_17)
    target_link_libraries(streaming_load_budget_test PRIVATE Threads::Threads)
    add_test(NAME streaming_load_budget COMMAND streaming_load_budget_test)

    add_executable(qwen35_paged_cache_test test/basic/test_qwen35_paged_cache.cpp)
    add_test(NAME qwen35_paged_cache COMMAND qwen35_paged_cache_test)

    add_executable(paged_cache_lru_test test/basic/test_paged_cache_lru.cpp)
    target_link_libraries(paged_cache_lru_test PRIVATE fastllm)
    add_test(NAME paged_cache_lru COMMAND paged_cache_lru_test)

    add_executable(paged_cache_batch_test test/basic/test_paged_cache_batch.cpp)
    target_link_libraries(paged_cache_batch_test PRIVATE fastllm)
    add_test(NAME paged_cache_batch COMMAND paged_cache_batch_test)
    set_tests_properties(paged_cache_batch PROPERTIES TIMEOUT 30)

    add_executable(paged_prefix_preview_test test/basic/test_paged_prefix_preview.cpp)
    target_link_libraries(paged_prefix_preview_test PRIVATE fastllm)
    add_test(NAME paged_prefix_preview COMMAND paged_prefix_preview_test)
    set_tests_properties(paged_prefix_preview PROPERTIES TIMEOUT 30)

    add_executable(multimodal_history_cache_test test/basic/test_multimodal_history_cache.cpp)
    target_link_libraries(multimodal_history_cache_test PRIVATE fastllm)
    add_test(NAME multimodal_history_cache COMMAND multimodal_history_cache_test)

    add_executable(legacy_paged_scheduler_test test/basic/test_legacy_paged_scheduler.cpp)
    target_link_libraries(legacy_paged_scheduler_test PRIVATE fastllm)
    fastllm_add_checked_test(legacy_paged_scheduler legacy_paged_scheduler_test "ALL_PASS" 60)
    set_tests_properties(legacy_paged_scheduler PROPERTIES RUN_SERIAL TRUE)

    add_executable(prefill_batch_scheduler_test test/basic/test_prefill_batch_scheduler.cpp)
    target_link_libraries(prefill_batch_scheduler_test PRIVATE fastllm)
    fastllm_add_checked_test(prefill_batch_scheduler prefill_batch_scheduler_test "ALL_PASS" 30)
    set_tests_properties(prefill_batch_scheduler PROPERTIES RUN_SERIAL TRUE)

    add_executable(pd_prefill_placement_test test/basic/test_pd_prefill_placement.cpp)
    target_include_directories(pd_prefill_placement_test PRIVATE include)
    fastllm_add_checked_test(pd_prefill_placement pd_prefill_placement_test "PASS PD shared-prefix" 30)

    add_executable(naive_prefix_queue_test test/basic/test_naive_prefix_queue.cpp)
    target_link_libraries(naive_prefix_queue_test PRIVATE fastllm)
    fastllm_add_checked_test(naive_prefix_queue naive_prefix_queue_test "ALL_PASS" 30)
    set_tests_properties(naive_prefix_queue PROPERTIES RUN_SERIAL TRUE)

    add_executable(pending_response_tokens_test test/basic/test_pending_response_tokens.cpp)
    target_link_libraries(pending_response_tokens_test PRIVATE fastllm)
    fastllm_add_checked_test(pending_response_tokens pending_response_tokens_test "ALL_PASS" 60)
    set_tests_properties(pending_response_tokens PROPERTIES RUN_SERIAL TRUE)

    add_executable(legacy_scheduler_history_test test/basic/test_legacy_scheduler_history.cpp)
    target_link_libraries(legacy_scheduler_history_test PRIVATE fastllm)
    fastllm_add_checked_test(legacy_scheduler_history legacy_scheduler_history_test "ALL_PASS" 60)
    set_tests_properties(legacy_scheduler_history PROPERTIES RUN_SERIAL TRUE)

    add_executable(mimo_tool_grammar_test test/basic/test_mimo_tool_grammar.cpp)
    target_include_directories(mimo_tool_grammar_test PRIVATE include)
    set_target_properties(mimo_tool_grammar_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME mimo_tool_grammar COMMAND mimo_tool_grammar_test)
    if(USE_CUDA)
        add_executable(token_constraint_cuda_test test/basic/test_token_constraint_cuda.cpp)
        target_link_libraries(token_constraint_cuda_test PRIVATE fastllm)
        target_include_directories(token_constraint_cuda_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME token_constraint_cuda COMMAND token_constraint_cuda_test)
        set_tests_properties(token_constraint_cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(mimo_tool_sampling_test test/basic/test_mimo_tool_sampling.cpp)
        target_link_libraries(mimo_tool_sampling_test PRIVATE fastllm)
        target_include_directories(mimo_tool_sampling_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME mimo_tool_sampling COMMAND mimo_tool_sampling_test)
        set_tests_properties(mimo_tool_sampling PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
                             RUN_SERIAL TRUE TIMEOUT 120)
    endif()

    add_executable(speculative_sampling_test test/basic/test_speculative_sampling.cpp)
    target_link_libraries(speculative_sampling_test PRIVATE fastllm)
    add_test(NAME speculative_sampling COMMAND speculative_sampling_test)
    add_executable(naive_n05_history_test test/basic/test_naive_n05_history.cpp)
    target_link_libraries(naive_n05_history_test PRIVATE fastllm)
    add_test(NAME naive_n05_history COMMAND naive_n05_history_test)
    set_tests_properties(naive_n05_history PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

    add_executable(mimo_dsa_config_test test/basic/test_mimo_dsa_config.cpp)
    target_link_libraries(mimo_dsa_config_test PRIVATE fastllm)
    add_test(NAME mimo_dsa_config COMMAND mimo_dsa_config_test)
    set_tests_properties(mimo_dsa_config PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS MiMo-V2 DSA configuration" TIMEOUT 30)
    foreach(mimo_invalid_config no_dsa fused_qkv shared_experts invalid_ep ep_without_tp)
        add_test(NAME mimo_dsa_reject_${mimo_invalid_config}
            COMMAND mimo_dsa_config_test ${mimo_invalid_config})
        set_tests_properties(mimo_dsa_reject_${mimo_invalid_config} PROPERTIES
            PASS_REGULAR_EXPRESSION "FastLLM Error: MiMo" TIMEOUT 30)
    endforeach()

    add_executable(hf_parallel_merge_test test/basic/test_hf_parallel_merge.cpp)
    target_link_libraries(hf_parallel_merge_test PRIVATE fastllm)
    fastllm_add_checked_test(hf_parallel_merge hf_parallel_merge_test
        "PASS parallel HF weight merging" 180)

    add_executable(qwen4_multimodal_cache_test test/basic/test_qwen4_multimodal_cache.cpp)
    target_link_libraries(qwen4_multimodal_cache_test PRIVATE fastllm)
    add_test(NAME qwen4_multimodal_cache COMMAND qwen4_multimodal_cache_test)

    add_executable(nvfp4_planar_test test/basic/test_nvfp4_planar.cpp)
    target_link_libraries(nvfp4_planar_test PRIVATE fastllm)
    add_test(NAME nvfp4_planar COMMAND nvfp4_planar_test)

    add_executable(reduce_batch_test test/basic/test_reduce_batch.cpp)
    target_link_libraries(reduce_batch_test PRIVATE fastllm)
    add_test(NAME reduce_batch COMMAND reduce_batch_test)
    set_tests_properties(reduce_batch PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

    if (USE_NUMAS)
        fastllm_add_checked_test(hf_parallel_host_moe hf_parallel_merge_test
            "PASS parallel host import" 120 --host-moe)
        set_tests_properties(hf_parallel_host_moe PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=0;FASTLLM_ACTIVATE_NUMA=ON" RUN_SERIAL TRUE)
        add_executable(numas_moe_batch_register_test test/basic/test_numas_moe_batch_register.cpp)
        target_link_libraries(numas_moe_batch_register_test PRIVATE fastllm)
        fastllm_add_checked_test(host_moe_direct_layouts numas_moe_batch_register_test
            "PASS: direct host expert layouts" 120 --direct-layouts)
        set_tests_properties(host_moe_direct_layouts PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=0" RUN_SERIAL TRUE)
        fastllm_add_checked_test(numas_moe_batch_register numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120)
        fastllm_add_checked_test(numas_moe_batch_register_boundaries numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120 --chunk-boundary)
        fastllm_add_checked_test(numas_moe_batch_register_unpinned numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120)
        fastllm_add_checked_test(numas_moe_batch_register_dual_numa numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120)
        set_tests_properties(numas_moe_batch_register numas_moe_batch_register_boundaries PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=1" RUN_SERIAL TRUE)
        set_tests_properties(numas_moe_batch_register_unpinned PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=0" RUN_SERIAL TRUE)
        set_tests_properties(numas_moe_batch_register_dual_numa PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_PINNED_WEIGHT=1" RUN_SERIAL TRUE)
        if (USE_CUDA)
            target_include_directories(numas_moe_batch_register_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            set_tests_properties(numas_moe_batch_register numas_moe_batch_register_boundaries numas_moe_batch_register_dual_numa PROPERTIES LABELS cuda)
        endif()
        add_executable(numas_v41_q2_moe_test test/basic/test_numas_v41_q2_moe.cpp)
        target_link_libraries(numas_v41_q2_moe_test PRIVATE fastllm)
        add_test(NAME numas_v41_q2_moe COMMAND numas_v41_q2_moe_test)
        add_test(NAME host_v41_q2_unbound COMMAND numas_v41_q2_moe_test --unbound)
        add_test(NAME host_v41_q2_decode_unbound COMMAND numas_v41_q2_moe_test decode 512 384 q2_0 --unbound)
        add_test(NAME host_v41_q2_verify_unbound COMMAND numas_v41_q2_moe_test verify 512 384 q2_0 --unbound)
        add_test(NAME host_v41_iq1_s_verify_unbound COMMAND numas_v41_q2_moe_test verify 512 384 --iq1-s --unbound)
        add_test(NAME host_v41_iq1_m_verify_unbound COMMAND numas_v41_q2_moe_test verify 512 384 --iq1-m --unbound)
        add_test(NAME host_v41_iq1_verify_unbound COMMAND numas_v41_q2_moe_test verify 512 768 iq1 --unbound)
        set_tests_properties(host_v41_iq1_s_verify_unbound host_v41_iq1_m_verify_unbound
            host_v41_iq1_verify_unbound PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        set_tests_properties(host_v41_q2_unbound host_v41_q2_decode_unbound host_v41_q2_verify_unbound PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0" RUN_SERIAL TRUE TIMEOUT 180)
        add_test(NAME host_v41_q2_placement_parity COMMAND numas_v41_q2_moe_test --unbound --parity)
        add_test(NAME host_v41_iq1_s_placement_parity COMMAND numas_v41_q2_moe_test --iq1-s --unbound --parity)
        add_test(NAME host_v41_iq1_m_placement_parity COMMAND numas_v41_q2_moe_test --iq1-m --unbound --parity)
        set_tests_properties(host_v41_q2_placement_parity host_v41_iq1_s_placement_parity
            host_v41_iq1_m_placement_parity PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0" RUN_SERIAL TRUE TIMEOUT 180)
        if (USE_CUDA)
            add_test(NAME host_v41_q2_cache_unbound COMMAND numas_v41_q2_moe_test cache 512 --unbound)
            add_test(NAME host_v41_q2_draft_unbound COMMAND numas_v41_q2_moe_test cache 512 draft --unbound)
            add_test(NAME host_v41_q2_prefill_unbound COMMAND numas_v41_q2_moe_test host 5120 2304 33 --unbound)
            add_test(NAME host_v41_iq1_s_prefill_unbound COMMAND numas_v41_q2_moe_test host 768 256 33 --iq1-s --unbound)
            add_test(NAME host_v41_iq1_m_prefill_unbound COMMAND numas_v41_q2_moe_test host 768 256 33 --iq1-m --unbound)
            set_tests_properties(host_v41_iq1_s_prefill_unbound host_v41_iq1_m_prefill_unbound PROPERTIES
                ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
            set_tests_properties(host_v41_q2_cache_unbound host_v41_q2_draft_unbound host_v41_q2_prefill_unbound PROPERTIES
                ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0" LABELS cuda RUN_SERIAL TRUE TIMEOUT 300)
        endif()
        add_test(NAME numas_v41_q2_decode COMMAND numas_v41_q2_moe_test decode 256 256)
        add_test(NAME numas_v41_q2_decode_model_inter COMMAND numas_v41_q2_moe_test decode 512 2304)
        add_test(NAME numas_v41_q2_decode_q8k COMMAND numas_v41_q2_moe_test decode 256 768 q2)
        add_test(NAME numas_v41_q2_decode_dual_numa COMMAND numas_v41_q2_moe_test decode 512 2304)
        add_test(NAME numas_v41_q2_verify COMMAND numas_v41_q2_moe_test verify 512 2304)
        add_test(NAME numas_v41_q2_verify_q8k COMMAND numas_v41_q2_moe_test verify 256 768 q2)
        add_test(NAME numas_v41_q2_verify_dual_numa COMMAND numas_v41_q2_moe_test verify 512 2304)
        add_test(NAME numas_v41_iq1_verify COMMAND numas_v41_q2_moe_test verify 512 768 iq1)
        add_test(NAME numas_v41_iq1_verify_dual_numa COMMAND numas_v41_q2_moe_test verify 512 768 iq1)
        add_test(NAME numas_v41_q2_0_decode COMMAND numas_v41_q2_moe_test decode 512 2304 q2_0)
        add_test(NAME numas_v41_q2_0_decode_blocks COMMAND numas_v41_q2_moe_test decode 512 384 q2_0)
        add_test(NAME numas_v41_q2_0_verify COMMAND numas_v41_q2_moe_test verify 512 384 q2_0)
        add_test(NAME numas_v41_q2_0_decode_dual_numa COMMAND numas_v41_q2_moe_test decode 512 384 q2_0)
        set_tests_properties(numas_v41_q2_decode numas_v41_q2_decode_model_inter numas_v41_q2_decode_q8k
            numas_v41_q2_verify numas_v41_q2_verify_q8k numas_v41_iq1_verify
            numas_v41_q2_0_decode numas_v41_q2_0_decode_blocks numas_v41_q2_0_verify PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0"
            RUN_SERIAL TRUE TIMEOUT 120)
        set_tests_properties(numas_v41_q2_decode_dual_numa numas_v41_q2_verify_dual_numa numas_v41_iq1_verify_dual_numa
            numas_v41_q2_0_decode_dual_numa PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0"
            RUN_SERIAL TRUE TIMEOUT 120)
        add_test(NAME disk_v41_q2_moe COMMAND numas_v41_q2_moe_test disk)
        if (USE_CUDA)
            add_test(NAME cuda_v41_q2_moe_cache COMMAND numas_v41_q2_moe_test cache 512)
            add_test(NAME cuda_v41_q2_moe_draft_cache COMMAND numas_v41_q2_moe_test cache 512 draft)
            set_tests_properties(cuda_v41_q2_moe_cache cuda_v41_q2_moe_draft_cache PROPERTIES
                LABELS "cuda;gguf;moe" RUN_SERIAL TRUE)
            add_test(NAME cuda_v41_q2_moe_prefill COMMAND numas_v41_q2_moe_test host 768)
            add_test(NAME cuda_v41_q2_moe_prefill_small COMMAND numas_v41_q2_moe_test host 256)
            add_test(NAME cuda_v41_q2_moe_prefill_model_shape COMMAND numas_v41_q2_moe_test host 5120 2304 33)
            set_tests_properties(cuda_v41_q2_moe_prefill cuda_v41_q2_moe_prefill_small cuda_v41_q2_moe_prefill_model_shape PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0"
                LABELS "cuda;gguf;moe" RUN_SERIAL TRUE TIMEOUT 300)
        endif()
        set_tests_properties(disk_v41_q2_moe PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0"
            RUN_SERIAL TRUE TIMEOUT 180)
        if (USE_CUDA)
            add_test(NAME disk_v41_q2_moe_cuda_prefill COMMAND numas_v41_q2_moe_test disk 512 cuda)
            set_tests_properties(disk_v41_q2_moe_cuda_prefill PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=1"
                RUN_SERIAL TRUE TIMEOUT 180 LABELS cuda)
        endif()
        set_tests_properties(numas_v41_q2_moe PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0"
            RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(numas_fp8_moe_bench tools/numas_fp8_moe_bench.cpp)
        target_link_libraries(numas_fp8_moe_bench PRIVATE fastllm)
        add_executable(numas_fp8_eager_moe_test test/basic/test_numas_fp8_eager_moe.cpp)
        target_link_libraries(numas_fp8_eager_moe_test PRIVATE fastllm)
        add_test(NAME numas_fp8_eager_moe COMMAND numas_fp8_eager_moe_test)
        add_test(NAME numas_fp8_eager_moe_avx2 COMMAND numas_fp8_eager_moe_test --avx2)
        add_test(NAME host_fp8_eager_moe_unbound COMMAND numas_fp8_eager_moe_test --unbound)
        add_test(NAME host_fp8_eager_moe_avx2_unbound COMMAND numas_fp8_eager_moe_test --avx2 --unbound)
        set_tests_properties(host_fp8_eager_moe_unbound host_fp8_eager_moe_avx2_unbound PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=4;FT_GPU_PREFILL=0" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        set_tests_properties(numas_fp8_eager_moe numas_fp8_eager_moe_avx2 PROPERTIES
            ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=0;FASTLLM_ACTIVATE_NUMA=ON"
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)
        if (USE_CUDA)
            target_include_directories(numas_fp8_eager_moe_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME numas_fp8_eager_moe_hybrid COMMAND numas_fp8_eager_moe_test --hybrid)
            add_test(NAME numas_fp8_eager_moe_hybrid_multicuda COMMAND numas_fp8_eager_moe_test --hybrid-dual)
            set_tests_properties(numas_fp8_eager_moe_hybrid numas_fp8_eager_moe_hybrid_multicuda PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=1;FASTLLM_ACTIVATE_NUMA=ON"
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()
        add_executable(numas_allowed_topology_test test/basic/test_numas_allowed_topology.cpp)
        target_link_libraries(numas_allowed_topology_test PRIVATE fastllm)
        fastllm_add_checked_test(numas_allowed_topology numas_allowed_topology_test
            "PASS: inherited NUMA topology" 60)
        set_tests_properties(numas_allowed_topology PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)

        add_executable(numas_nvfp4_moe_test test/basic/test_numas_nvfp4_moe.cpp)
        target_link_libraries(numas_nvfp4_moe_test PRIVATE fastllm)
        add_test(NAME numas_nvfp4_moe COMMAND numas_nvfp4_moe_test)
        add_test(NAME numas_nvfp4_moe_avx2 COMMAND numas_nvfp4_moe_test --avx2)
        add_test(NAME host_nvfp4_moe_unbound COMMAND numas_nvfp4_moe_test --unbound)
        add_test(NAME host_nvfp4_moe_avx2_unbound COMMAND numas_nvfp4_moe_test --avx2 --unbound)
        set_tests_properties(host_nvfp4_moe_unbound host_nvfp4_moe_avx2_unbound PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=6;FT_GPU_PREFILL=0" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        set_tests_properties(numas_nvfp4_moe numas_nvfp4_moe_avx2 PROPERTIES
            ENVIRONMENT "FT_NUMAS=2;FT_THREADS=6;FT_GPU_PREFILL=0"
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        if (USE_CUDA)
            add_executable(numas_moe_pipeline_test test/basic/test_numas_moe_pipeline.cpp)
            target_link_libraries(numas_moe_pipeline_test PRIVATE fastllm)
            target_include_directories(numas_moe_pipeline_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(numas_moe_pipeline numas_moe_pipeline_test "PASS: NUMA pipeline private staging" 120)
            set_tests_properties(numas_moe_pipeline PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=1;FT_EXPERT_LIMIT=32"
                LABELS "cuda;numa;multigpu" RUN_SERIAL TRUE)
            add_executable(numas_nvfp4_hybrid_cold_test test/basic/test_numas_nvfp4_hybrid_cold.cpp)
            target_link_libraries(numas_nvfp4_hybrid_cold_test PRIVATE fastllm)
            target_include_directories(numas_nvfp4_hybrid_cold_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME numas_nvfp4_hybrid_cold COMMAND numas_nvfp4_hybrid_cold_test)
            set_tests_properties(numas_nvfp4_hybrid_cold PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_GPU_PREFILL=1;FT_EXPERT_LIMIT=0"
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()
    endif()

    add_executable(regressionOps test/ops/regressionOps.cpp)
    target_link_libraries(regressionOps fastllm)
    add_executable(deepseekV41BoundedReplayRegression test/ops/deepseekV41BoundedReplayRegression.cpp)
    target_link_libraries(deepseekV41BoundedReplayRegression fastllm)
    add_executable(deepseekV41PrecisionRegression test/ops/deepseekV41PrecisionRegression.cpp)
    target_link_libraries(deepseekV41PrecisionRegression fastllm)
    add_test(NAME deepseekV41PrecisionCpu COMMAND deepseekV41PrecisionRegression)
    add_test(NAME deepseekV41PrecisionCpuFallback COMMAND deepseekV41PrecisionRegression)
    set_tests_properties(deepseekV41PrecisionCpuFallback PROPERTIES
        ENVIRONMENT "FASTLLM_DSV4_DISABLE_CPU_MOE_FAST=1")
    add_executable(deepseekV41ImagePrefixRegression test/ops/deepseekV41ImagePrefixRegression.cpp)
    target_link_libraries(deepseekV41ImagePrefixRegression PRIVATE fastllm)
    fastllm_add_checked_test(deepseekV41ImagePrefix deepseekV41ImagePrefixRegression
        "DeepSeek-V4.1 image prefix regression: PASS" 60)
    add_executable(legacyMultimodalRequestIsolation test/basic/test_legacy_multimodal_request_isolation.cpp)
    target_link_libraries(legacyMultimodalRequestIsolation PRIVATE fastllm)
    fastllm_add_checked_test(legacyMultimodalRequestIsolation legacyMultimodalRequestIsolation
        "Queued multimodal/text request isolation: PASS" 60)
    if (USE_CUDA)
        target_include_directories(deepseekV41PrecisionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if (TARGET fastllm_mxfp8_linear_sm103)
            add_executable(cuda_blackwell_mxfp8_linear_test test/basic/test_cuda_blackwell_mxfp8_linear.cpp)
            target_link_libraries(cuda_blackwell_mxfp8_linear_test PRIVATE fastllm)
            target_include_directories(cuda_blackwell_mxfp8_linear_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_blackwell_mxfp8_linear COMMAND cuda_blackwell_mxfp8_linear_test)
            set_tests_properties(cuda_blackwell_mxfp8_linear PROPERTIES LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endif()
        if (FASTLLM_CUDA_SM120_SOURCES)
            add_executable(cuda_v41_mxfp4_test test/basic/test_cuda_v41_mxfp4.cpp)
            target_link_libraries(cuda_v41_mxfp4_test PRIVATE fastllm)
            target_include_directories(cuda_v41_mxfp4_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cuda_v41_mxfp4 cuda_v41_mxfp4_test "PASS V4.1 W4A8:" 300)
            set_tests_properties(cuda_v41_mxfp4 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            add_executable(cuda_mxfp8_linear_test test/basic/test_cuda_mxfp8_linear.cpp)
            target_link_libraries(cuda_mxfp8_linear_test PRIVATE fastllm)
            target_include_directories(cuda_mxfp8_linear_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_mxfp8_linear COMMAND cuda_mxfp8_linear_test)
            set_tests_properties(cuda_mxfp8_linear PROPERTIES
                                 LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endif()
        add_test(NAME deepseekV41PrecisionCuda COMMAND deepseekV41PrecisionRegression --cuda)
        if (NOT USE_ROCM)
            add_executable(deepseekV41LoadPlacement test/ops/deepseekV41LoadPlacement.cpp)
            target_link_libraries(deepseekV41LoadPlacement PRIVATE fastllm)
            target_include_directories(deepseekV41LoadPlacement PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41LoadPlacement deepseekV41LoadPlacement
                "PASS: V4.1 load placement" 60)
            fastllm_add_checked_test(deepseekV41LoadPlacementReference deepseekV41LoadPlacement
                "PASS: V4.1 load placement reference" 60 --reference)
            set_tests_properties(deepseekV41LoadPlacement deepseekV41LoadPlacementReference
                PROPERTIES LABELS cuda)
            add_executable(deepseekV41PpEpRegression test/ops/deepseekV41PpEpRegression.cpp)
            target_link_libraries(deepseekV41PpEpRegression PRIVATE fastllm)
            target_include_directories(deepseekV41PpEpRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41PpEp deepseekV41PpEpRegression
                "PASS: V4.1 PP3 EP3" 120)
            set_tests_properties(deepseekV41PpEp PROPERTIES LABELS "cuda;multigpu" RUN_SERIAL TRUE)
            add_executable(deepseekV41Mxfp4PpRegression test/ops/deepseekV41Mxfp4PpRegression.cpp)
            target_link_libraries(deepseekV41Mxfp4PpRegression PRIVATE fastllm)
            target_include_directories(deepseekV41Mxfp4PpRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME deepseekV41Mxfp4Pp COMMAND deepseekV41Mxfp4PpRegression)
            add_test(NAME deepseekV41Mxfp4Ep COMMAND deepseekV41Mxfp4PpRegression --ep)
            add_test(NAME deepseekV41Mxfp4Verify COMMAND deepseekV41Mxfp4PpRegression --verify)
            set_tests_properties(deepseekV41Mxfp4Pp deepseekV41Mxfp4Ep deepseekV41Mxfp4Verify
                PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
            add_executable(cuda_gguf_q4_k_test test/basic/test_cuda_gguf_q4_k.cu)
            target_include_directories(cuda_gguf_q4_k_test PRIVATE src/devices/cuda)
            target_link_libraries(cuda_gguf_q4_k_test PRIVATE fastllm)
            add_test(NAME cuda_gguf_q4_k COMMAND cuda_gguf_q4_k_test)
            set_tests_properties(cuda_gguf_q4_k PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
            add_executable(deepseekV41GgufWoARegression test/ops/deepseekV41GgufWoARegression.cpp)
            target_link_libraries(deepseekV41GgufWoARegression PRIVATE fastllm)
            target_include_directories(deepseekV41GgufWoARegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41GgufWoA deepseekV41GgufWoARegression
                "PASS: GGUF grouped WoA TP and batch" 300)
            set_tests_properties(deepseekV41GgufWoA PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(deepseekV41GgufIndexedRegression test/ops/deepseekV41GgufIndexedRegression.cpp)
            target_link_libraries(deepseekV41GgufIndexedRegression PRIVATE fastllm)
            target_include_directories(deepseekV41GgufIndexedRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41GgufBatch deepseekV41GgufIndexedRegression
                "PASS: V4.1 IQ small-batch projections" 300 --batch-grid)
            set_tests_properties(deepseekV41GgufBatch PROPERTIES LABELS cuda)
            fastllm_add_checked_test(deepseekV41GgufHostPrefill deepseekV41GgufIndexedRegression
                "PASS: V4.1 host grouped prefill" 300 --host-prefill)
            set_tests_properties(deepseekV41GgufHostPrefill PROPERTIES LABELS cuda)
            fastllm_add_checked_test(deepseekV41GgufHybrid deepseekV41GgufIndexedRegression
                "PASS: V4.1 hybrid GGUF" 300 --hybrid)
            set_tests_properties(deepseekV41GgufHybrid PROPERTIES LABELS cuda)
            fastllm_add_checked_test(deepseekV41GgufCache deepseekV41GgufIndexedRegression
                "PASS: V4.1 resident GGUF canonical cache" 300 --cache)
            set_tests_properties(deepseekV41GgufCache PROPERTIES LABELS cuda)
            fastllm_add_checked_test(deepseekV41GgufStream deepseekV41GgufIndexedRegression
                "PASS: V4.1 zero-budget GGUF decode streaming" 300 --stream)
            set_tests_properties(deepseekV41GgufStream PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(deepseekV41GgufCooperative deepseekV41GgufIndexedRegression
                "PASS: V4.1 cooperative GGUF decode" 300 --cooperative)
            set_tests_properties(deepseekV41GgufCooperative PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(deepseekV41GgufCooperativeCache deepseekV41GgufIndexedRegression
                "PASS: V4.1 cached cooperative verify" 300 --cooperative-cache)
            set_tests_properties(deepseekV41GgufCooperativeCache PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(deepseekV41GgufCooperativePartialCache deepseekV41GgufIndexedRegression
                "PASS: V4.1 cached cooperative verify" 300 --cooperative-partial-cache)
            set_tests_properties(deepseekV41GgufCooperativePartialCache PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(deepseekV41GgufPrefillCache deepseekV41GgufIndexedRegression
                "PASS: V4.1 GGUF prefill admission and resident reuse" 300 --prefill-cache)
            set_tests_properties(deepseekV41GgufPrefillCache PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_test(NAME deepseekV41GgufIndexed COMMAND deepseekV41GgufIndexedRegression)
            add_test(NAME deepseekV41GgufGrouped COMMAND deepseekV41GgufIndexedRegression --grouped-full)
            add_test(NAME deepseekV41GgufGroupedSparse COMMAND deepseekV41GgufIndexedRegression --sparse)
            set_tests_properties(deepseekV41GgufIndexed deepseekV41GgufGrouped deepseekV41GgufGroupedSparse
                PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
        endif()
        set_tests_properties(deepseekV41PrecisionCuda PROPERTIES LABELS cuda TIMEOUT 300)
        add_executable(deepseekV41TpRegression test/ops/deepseekV41TpRegression.cpp)
        target_link_libraries(deepseekV41TpRegression PRIVATE fastllm)
        target_include_directories(deepseekV41TpRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME deepseekV41Tp COMMAND deepseekV41TpRegression)
        set_tests_properties(deepseekV41Tp PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
        add_executable(deepseekV41TpGraphRegression test/ops/deepseekV41TpGraphRegression.cpp)
        target_link_libraries(deepseekV41TpGraphRegression PRIVATE fastllm)
        target_include_directories(deepseekV41TpGraphRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_executable(deepseekV41DecodeOptimizationRegression test/ops/deepseekV41DecodeOptimizationRegression.cpp)
        target_link_libraries(deepseekV41DecodeOptimizationRegression PRIVATE fastllm)
        target_include_directories(deepseekV41DecodeOptimizationRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME deepseekV41DecodeOptimization COMMAND deepseekV41DecodeOptimizationRegression)
        set_tests_properties(deepseekV41DecodeOptimization PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
        add_executable(deepseekV41Sm75QuantAttentionRegression test/ops/deepseekV41Sm75QuantAttentionRegression.cpp)
        target_link_libraries(deepseekV41Sm75QuantAttentionRegression PRIVATE fastllm)
        target_include_directories(deepseekV41Sm75QuantAttentionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME deepseekV41Sm75QuantAttention COMMAND deepseekV41Sm75QuantAttentionRegression)
        set_tests_properties(deepseekV41Sm75QuantAttention PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
        if (NOT USE_ROCM)
            add_executable(deepseekV41BatchAttentionRegression test/ops/deepseekV41BatchAttentionRegression.cpp)
            target_link_libraries(deepseekV41BatchAttentionRegression PRIVATE fastllm)
            target_include_directories(deepseekV41BatchAttentionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_compile_definitions(deepseekV41BatchAttentionRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
            fastllm_add_checked_test(deepseekV41BatchAttention deepseekV41BatchAttentionRegression
                "PASS [0-9]+ mixed KV attention requests bitwise identical" 300)
            set_tests_properties(deepseekV41BatchAttention PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(deepseekV41SmallIndexerRegression test/ops/deepseekV41SmallIndexerRegression.cpp)
            target_link_libraries(deepseekV41SmallIndexerRegression PRIVATE fastllm)
            target_include_directories(deepseekV41SmallIndexerRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_compile_definitions(deepseekV41SmallIndexerRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
            fastllm_add_checked_test(deepseekV41SmallIndexer deepseekV41SmallIndexerRegression
                "PASS [0-9]+ small-chunk indexer rows bitwise identical" 300)
            add_executable(deepseekV41TopKRegression test/ops/deepseekV41TopKRegression.cpp)
            target_link_libraries(deepseekV41TopKRegression PRIVATE fastllm)
            target_include_directories(deepseekV41TopKRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_compile_definitions(deepseekV41TopKRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
            fastllm_add_checked_test(deepseekV41TopK deepseekV41TopKRegression
                "PASS [0-9]+ cases x 3 changing-input graph replays" 900)
            fastllm_add_checked_test(deepseekV41TopKLongContext deepseekV41TopKRegression
                "PASS [0-9]+ cases x 3 changing-input graph replays" 900 --long-context)
            fastllm_add_checked_test(deepseekV41CandidateBlocks deepseekV41TopKRegression
                "PASS [0-9]+ candidate masks x 3 changing inputs" 900 --candidates)
            set_tests_properties(deepseekV41SmallIndexer deepseekV41TopK deepseekV41TopKLongContext deepseekV41CandidateBlocks
                PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(deepseekV41FullDecodeRegression test/ops/deepseekV41FullDecodeRegression.cpp)
            target_link_libraries(deepseekV41FullDecodeRegression PRIVATE fastllm)
            target_include_directories(deepseekV41FullDecodeRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41FullDecode deepseekV41FullDecodeRegression
                "PASS [0-9]+ changing-context graph replays; stress=0" 300)
            foreach(index_heads IN ITEMS 1 17 64)
                fastllm_add_checked_test(deepseekV41IndexHeads${index_heads} deepseekV41FullDecodeRegression
                    "PASS [0-9]+ changing-context graph replays; stress=0" 300 --index-heads=${index_heads})
                set_tests_properties(deepseekV41IndexHeads${index_heads} PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            endforeach()
            fastllm_add_checked_test(deepseekV41FullDecodeStress deepseekV41FullDecodeRegression
                "PASS [0-9]+ changing-context graph replays; stress=1" 300 --stress)
            fastllm_add_checked_test(deepseekV41FullDecodePooled deepseekV41FullDecodeRegression
                "PASS [0-9]+ changing-context graph replays; stress=0" 300 --pooled)
            fastllm_add_checked_test(deepseekV41FullDecodeFP8 deepseekV41FullDecodeRegression
                "PASS [0-9]+ FP8 full decode rows" 900 --fp8)
            fastllm_add_checked_test(deepseekV41FullDecodeFP8LongContext deepseekV41FullDecodeRegression
                "PASS [0-9]+ FP8 full decode rows" 900 --fp8 --long-context)
            fastllm_add_checked_test(deepseekV41FullDecodeFP4 deepseekV41FullDecodeRegression
                "PASS [0-9]+ FP4 full decode rows" 900 --fp4)
            fastllm_add_checked_test(deepseekV41FullDecodeFP4LongContext deepseekV41FullDecodeRegression
                "PASS [0-9]+ FP4 full decode rows" 900 --fp4 --long-context)
            fastllm_add_checked_test(deepseekV41FullVerify deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 300 --verify)
            fastllm_add_checked_test(deepseekV41FullVerifyFP8 deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 900 --verify --fp8)
            fastllm_add_checked_test(deepseekV41FullVerifyFP4 deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 900 --verify --fp4)
            fastllm_add_checked_test(deepseekV41AttentionLocality deepseekV41FullDecodeRegression
                "PASS [0-9]+ attention locality checks" 60 --locality)
            fastllm_add_checked_test(deepseekV41VerifyIndexHeads17 deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 300 --verify --index-heads=17)
            fastllm_add_checked_test(deepseekV41FullDecodeLongContext deepseekV41FullDecodeRegression
                "PASS [0-9]+ changing-context graph replays; stress=0" 900 --long-context)
            fastllm_add_checked_test(deepseekV41FullVerifyLongContext deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 900 --verify --long-context)
            fastllm_add_checked_test(deepseekV41CandidateReuse deepseekV41FullDecodeRegression
                "PASS [0-9]+ changing-context graph replays; stress=0" 900 --shared-candidates --long-context)
            fastllm_add_checked_test(deepseekV41CandidateReuseVerify deepseekV41FullDecodeRegression
                "PASS [0-9]+ full verify graph replays" 900 --verify --shared-candidates --long-context)
            set_tests_properties(deepseekV41FullDecode deepseekV41FullDecodeStress
                deepseekV41FullDecodeFP8 deepseekV41FullDecodeFP8LongContext
                deepseekV41FullDecodeFP4 deepseekV41FullDecodeFP4LongContext
                deepseekV41FullDecodePooled deepseekV41FullVerify deepseekV41FullVerifyFP8 deepseekV41FullVerifyFP4
                deepseekV41VerifyIndexHeads17 deepseekV41AttentionLocality
                deepseekV41FullDecodeLongContext deepseekV41FullVerifyLongContext
                deepseekV41CandidateReuse deepseekV41CandidateReuseVerify
                PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(deepseekV41DecodeProjectionRegression test/ops/deepseekV41DecodeProjectionRegression.cpp)
            target_link_libraries(deepseekV41DecodeProjectionRegression PRIVATE fastllm)
            target_include_directories(deepseekV41DecodeProjectionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41DecodeProjections deepseekV41DecodeProjectionRegression
                "PASS V4.1 decode projections" 300)
            set_tests_properties(deepseekV41DecodeProjections PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(deepseekV41QKVPreparationRegression test/ops/deepseekV41QKVPreparationRegression.cpp)
            target_link_libraries(deepseekV41QKVPreparationRegression PRIVATE fastllm)
            target_include_directories(deepseekV41QKVPreparationRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41QKVPreparation deepseekV41QKVPreparationRegression
                "PASS V4.1 QKV preparation" 300)
            set_tests_properties(deepseekV41QKVPreparation PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(multiCudaReplicatedRowsRegression test/ops/multiCudaReplicatedRowsRegression.cpp)
            target_link_libraries(multiCudaReplicatedRowsRegression PRIVATE fastllm)
            target_include_directories(multiCudaReplicatedRowsRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(multiCudaReplicatedRows multiCudaReplicatedRowsRegression
                "PASS [0-9]+ replicated row slices" 300)
            set_tests_properties(multiCudaReplicatedRows PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(multiCudaRepeatRegression test/ops/multiCudaRepeatRegression.cpp)
            target_link_libraries(multiCudaRepeatRegression PRIVATE fastllm)
            target_include_directories(multiCudaRepeatRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(multiCudaRepeat multiCudaRepeatRegression
                "PASS [0-9]+ INT16/FP8_E4M3 rejection and CUDA fallback checks" 300)
            set_tests_properties(multiCudaRepeat PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(bfloat16FloatOutputRegression test/ops/bfloat16FloatOutputRegression.cpp)
            target_link_libraries(bfloat16FloatOutputRegression PRIVATE fastllm)
            target_include_directories(bfloat16FloatOutputRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(bfloat16FloatOutput bfloat16FloatOutputRegression
                "PASS [0-9]+ BF16 FP32-output oracle checks" 300)
            set_tests_properties(bfloat16FloatOutput PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(cudaBorrowedConversionRegression test/ops/cudaBorrowedConversionRegression.cpp)
            target_link_libraries(cudaBorrowedConversionRegression PRIVATE fastllm)
            target_include_directories(cudaBorrowedConversionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cudaBorrowedConversion cudaBorrowedConversionRegression
                "PASS [0-9]+ borrowed CUDA conversions" 300)
            set_tests_properties(cudaBorrowedConversion PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(cudaBlockTransposeRegression test/ops/cudaBlockTransposeRegression.cpp)
            target_link_libraries(cudaBlockTransposeRegression PRIVATE fastllm)
            target_include_directories(cudaBlockTransposeRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cudaBlockTranspose cudaBlockTransposeRegression
                "PASS [0-9]+ block transpose oracle" 120)
            set_tests_properties(cudaBlockTranspose PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(multiCudaOutputGatherRegression test/ops/multiCudaOutputGatherRegression.cpp)
            target_link_libraries(multiCudaOutputGatherRegression PRIVATE fastllm)
            target_include_directories(multiCudaOutputGatherRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(multiCudaOutputGather multiCudaOutputGatherRegression
                "PASS [0-9]+ persistent gathered projections" 300)
            set_tests_properties(multiCudaOutputGather PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(deepseekV41DraftPositionRegression test/ops/deepseekV41DraftPositionRegression.cpp)
            target_link_libraries(deepseekV41DraftPositionRegression PRIVATE fastllm)
            target_include_directories(deepseekV41DraftPositionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41DraftPosition deepseekV41DraftPositionRegression
                "PASS [0-9]+ dynamic draft positions" 300)
            set_tests_properties(deepseekV41DraftPosition PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(multiCudaHybridMoeRegression test/ops/multiCudaHybridMoeRegression.cpp)
            target_link_libraries(multiCudaHybridMoeRegression PRIVATE fastllm)
            target_include_directories(multiCudaHybridMoeRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(multiCudaHybridMoe multiCudaHybridMoeRegression
                "PASS [0-9]+ hybrid EP batches" 300)
            set_tests_properties(multiCudaHybridMoe PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(deepseekV41DsparkCommitRegression test/ops/deepseekV41DsparkCommitRegression.cpp)
            target_link_libraries(deepseekV41DsparkCommitRegression PRIVATE fastllm)
            target_include_directories(deepseekV41DsparkCommitRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41DsparkCommit deepseekV41DsparkCommitRegression
                "PASS [0-9]+ TP8 DSpark commits" 300)
            set_tests_properties(deepseekV41DsparkCommit PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(deepseekV41SwigluRegression test/ops/deepseekV41SwigluRegression.cpp)
            target_link_libraries(deepseekV41SwigluRegression PRIVATE fastllm)
            target_include_directories(deepseekV41SwigluRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41Swiglu deepseekV41SwigluRegression
                "PASS [0-9]+ SwiGLU cases" 300)
            set_tests_properties(deepseekV41Swiglu PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(deepseekV41EngramProjectionRegression test/ops/deepseekV41EngramProjectionRegression.cpp)
            target_link_libraries(deepseekV41EngramProjectionRegression PRIVATE fastllm)
            target_include_directories(deepseekV41EngramProjectionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41EngramProjection deepseekV41EngramProjectionRegression
                "PASS Engram projection" 300)
            fastllm_add_checked_test(deepseekV41SharedProjection deepseekV41EngramProjectionRegression
                "PASS Shared projection" 300 --shared)
            set_tests_properties(deepseekV41EngramProjection deepseekV41SharedProjection
                PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(deepseekV41EngramRegression test/ops/deepseekV41EngramRegression.cpp)
            target_link_libraries(deepseekV41EngramRegression PRIVATE fastllm)
            target_include_directories(deepseekV41EngramRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(deepseekV41Engram deepseekV41EngramRegression
                "PASS Engram sharded gather" 300)
            set_tests_properties(deepseekV41Engram PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            add_executable(fp8BFloat16CacheRegression test/ops/fp8BFloat16CacheRegression.cpp)
            target_link_libraries(fp8BFloat16CacheRegression PRIVATE fastllm)
            target_include_directories(fp8BFloat16CacheRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(fp8BFloat16Cache fp8BFloat16CacheRegression
                "PASS BF16 FP8 auxiliary cache" 300)
            set_tests_properties(fp8BFloat16Cache PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            add_executable(mxfp8DenseRegression test/ops/mxfp8DenseRegression.cpp)
            target_link_libraries(mxfp8DenseRegression PRIVATE fastllm)
            target_include_directories(mxfp8DenseRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(mxfp8Dense mxfp8DenseRegression
                "PASS [0-9]+ eager [+] graph shapes" 300)
            set_tests_properties(mxfp8Dense PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        endif()
    endif()
    add_executable(nvfp4Block32GemmRegression test/ops/nvfp4Block32GemmRegression.cpp)
    target_link_libraries(nvfp4Block32GemmRegression fastllm)
    add_test(NAME nvfp4_block32_gemm COMMAND nvfp4Block32GemmRegression)
    add_test(NAME nvfp4_block32_gemm_avx2 COMMAND nvfp4Block32GemmRegression --avx2)
    if (USE_CUDA AND NOT USE_ROCM)
        add_executable(deepseekV4WoAGemmRegression test/ops/deepseekV4WoAGemmRegression.cpp)
        target_link_libraries(deepseekV4WoAGemmRegression PRIVATE fastllm)
        target_include_directories(deepseekV4WoAGemmRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME deepseekV4WoAGemm COMMAND deepseekV4WoAGemmRegression)
        set_tests_properties(deepseekV4WoAGemm PROPERTIES LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77)
    endif()
    add_executable(deepseekV41OpsRegression test/ops/deepseekV41OpsRegression.cpp)
    target_link_libraries(deepseekV41OpsRegression fastllm)
    if (USE_CUDA)
        target_include_directories(deepseekV41OpsRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    endif()
    add_test(NAME deepseek_v41_ops COMMAND deepseekV41OpsRegression)
    set_tests_properties(deepseek_v41_ops PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_executable(contextExtensionRegression test/ops/contextExtension.cpp)
    target_link_libraries(contextExtensionRegression fastllm)
    add_test(NAME context_extension_cpu COMMAND contextExtensionRegression)
    if (USE_CUDA AND NOT USE_ROCM)
        add_executable(multimodal_workspace_test test/basic/test_multimodal_workspace.cpp)
        target_include_directories(multimodal_workspace_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(multimodal_workspace_test PRIVATE fastllm)
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Inject allocation failures in the test, without runtime flags.
            target_compile_definitions(multimodal_workspace_test PRIVATE FASTLLM_TEST_WRAP_WORKSPACE)
            target_link_libraries(multimodal_workspace_test PRIVATE "-Wl,--wrap=FastllmCudaTryDirectMalloc")
        endif()
        add_test(NAME multimodal_workspace COMMAND multimodal_workspace_test)
        set_tests_properties(multimodal_workspace PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(qwen35_vision_tp_test test/basic/test_qwen35_vision_tp.cpp)
        target_link_libraries(qwen35_vision_tp_test PRIVATE fastllm)
        add_test(NAME qwen35_vision_tp COMMAND qwen35_vision_tp_test)
        set_tests_properties(qwen35_vision_tp PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
        add_executable(qwen35_prefix_managers_test test/basic/test_qwen35_prefix_managers.cpp)
        target_link_libraries(qwen35_prefix_managers_test PRIVATE fastllm)
        add_test(NAME qwen35_prefix_managers COMMAND qwen35_prefix_managers_test)
        # Manager tensors stay on CPU, but Qwen model destruction touches CUDA.
        set_tests_properties(qwen35_prefix_managers PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(deepseekV41SamplingRegression test/ops/deepseekV41SamplingRegression.cpp)
        target_include_directories(deepseekV41SamplingRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseekV41SamplingRegression PRIVATE fastllm)
        add_test(NAME deepseek_v41_sampling COMMAND deepseekV41SamplingRegression)
        set_tests_properties(deepseek_v41_sampling PROPERTIES
                             LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(toolConstrainedSamplingRegression test/ops/toolConstrainedSamplingRegression.cpp)
        target_include_directories(toolConstrainedSamplingRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_definitions(toolConstrainedSamplingRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
        target_link_libraries(toolConstrainedSamplingRegression PRIVATE fastllm)
        add_test(NAME tool_constrained_sampling COMMAND toolConstrainedSamplingRegression)
        set_tests_properties(tool_constrained_sampling PROPERTIES LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_shared_kv_prefill_test test/basic/test_deepseek_v41_shared_kv_prefill.cpp)
        target_include_directories(deepseek_v41_shared_kv_prefill_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_shared_kv_prefill_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_shared_kv_prefill COMMAND deepseek_v41_shared_kv_prefill_test)
        set_tests_properties(deepseek_v41_shared_kv_prefill PROPERTIES

                             LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseekV41DsparkSamplingRegression test/ops/deepseekV41DsparkSamplingRegression.cpp)
        target_include_directories(deepseekV41DsparkSamplingRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_definitions(deepseekV41DsparkSamplingRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
        target_link_libraries(deepseekV41DsparkSamplingRegression PRIVATE fastllm)
        add_test(NAME deepseek_v41_dspark_sampling COMMAND deepseekV41DsparkSamplingRegression)
        set_tests_properties(deepseek_v41_dspark_sampling PROPERTIES
                             LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseekV41DsparkBatchSamplingRegression test/ops/deepseekV41DsparkBatchSamplingRegression.cpp)
        target_include_directories(deepseekV41DsparkBatchSamplingRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_definitions(deepseekV41DsparkBatchSamplingRegression PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
        target_link_libraries(deepseekV41DsparkBatchSamplingRegression PRIVATE fastllm)
        add_test(NAME deepseek_v41_dspark_batch_sampling COMMAND deepseekV41DsparkBatchSamplingRegression)
        set_tests_properties(deepseek_v41_dspark_batch_sampling PROPERTIES
                             LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_hybrid_attention_test test/basic/test_deepseek_v41_hybrid_attention.cpp)
        target_include_directories(deepseek_v41_hybrid_attention_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_hybrid_attention_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_hybrid_attention COMMAND deepseek_v41_hybrid_attention_test)
        set_tests_properties(deepseek_v41_hybrid_attention PROPERTIES
                             LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_cache_readers_test test/basic/test_deepseek_v41_cache_readers.cpp)
        target_include_directories(deepseek_v41_cache_readers_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_cache_readers_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_cache_readers COMMAND deepseek_v41_cache_readers_test)
        set_tests_properties(deepseek_v41_cache_readers PROPERTIES
                             LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(cuda_v41_commit_batch_test test/basic/test_cuda_v41_commit_batch.cpp)
        target_include_directories(cuda_v41_commit_batch_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_v41_commit_batch_test PRIVATE fastllm)
        add_test(NAME cuda_v41_commit_batch COMMAND cuda_v41_commit_batch_test)
        set_tests_properties(cuda_v41_commit_batch PROPERTIES
                             LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_indexer_fp4_test test/basic/test_deepseek_v41_indexer_fp4.cpp)
        target_include_directories(deepseek_v41_indexer_fp4_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_indexer_fp4_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_indexer_fp4 COMMAND deepseek_v41_indexer_fp4_test)
        set_tests_properties(deepseek_v41_indexer_fp4 PROPERTIES
                             LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_topk_test test/basic/test_deepseek_v41_topk.cpp)
        target_include_directories(deepseek_v41_topk_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_topk_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_topk COMMAND deepseek_v41_topk_test)
        set_tests_properties(deepseek_v41_topk PROPERTIES
                             LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(deepseek_v41_prefill_test test/basic/test_deepseek_v41_prefill.cpp)
        target_include_directories(deepseek_v41_prefill_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(deepseek_v41_prefill_test PRIVATE fastllm)
        add_test(NAME deepseek_v41_prefill COMMAND deepseek_v41_prefill_test)
        set_tests_properties(deepseek_v41_prefill PROPERTIES
                             LABELS cuda TIMEOUT 300 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(qwen35_mtp_tp_test test/basic/test_qwen35_mtp_tp.cpp)
        target_link_libraries(qwen35_mtp_tp_test PRIVATE fastllm)
        add_test(NAME qwen35_mtp_tp COMMAND qwen35_mtp_tp_test)
        # The fused P2P residual reduction requires at least 4096 elements.
        # Keep the broader small-model suite and exercise that path separately.
        add_executable(qwen35_mtp_tp_wide_test test/basic/test_qwen35_mtp_tp.cpp)
        target_compile_definitions(qwen35_mtp_tp_wide_test PRIVATE FASTLLM_TEST_MTP_WIDTH=4096)
        target_link_libraries(qwen35_mtp_tp_wide_test PRIVATE fastllm)
        add_test(NAME qwen35_mtp_tp_wide COMMAND qwen35_mtp_tp_wide_test --smoke)
        set_tests_properties(qwen35_mtp_tp qwen35_mtp_tp_wide
                             PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                             PASS_REGULAR_EXPRESSION "TOTAL [0-9]+ PASS")
        add_executable(qwen35_dflash_batch_snapshots_test test/basic/test_qwen35_dflash_batch_snapshots.cpp)
        target_link_libraries(qwen35_dflash_batch_snapshots_test PRIVATE fastllm)
        add_test(NAME qwen35_dflash_batch_snapshots COMMAND qwen35_dflash_batch_snapshots_test)
        set_tests_properties(qwen35_dflash_batch_snapshots PROPERTIES
                             LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(cuda_dflash_accepted_test test/basic/test_cuda_dflash_accepted.cpp)
        target_link_libraries(cuda_dflash_accepted_test PRIVATE fastllm)
        add_test(NAME cuda_dflash_accepted COMMAND cuda_dflash_accepted_test)
        set_tests_properties(cuda_dflash_accepted PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(cuda_qwen4_hyper_projection_types_test test/basic/test_cuda_qwen4_hyper_projection_types.cu)
        target_link_libraries(cuda_qwen4_hyper_projection_types_test PRIVATE fastllm)
        set_target_properties(cuda_qwen4_hyper_projection_types_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_qwen4_hyper_projection_types COMMAND cuda_qwen4_hyper_projection_types_test)
        set_tests_properties(cuda_qwen4_hyper_projection_types PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(cuda_qwen4_tp_mtp_sampling_test test/basic/test_cuda_qwen4_tp_mtp_sampling.cpp)
        target_link_libraries(cuda_qwen4_tp_mtp_sampling_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_tp_mtp_sampling_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_qwen4_tp_mtp_sampling COMMAND cuda_qwen4_tp_mtp_sampling_test)
        set_tests_properties(cuda_qwen4_tp_mtp_sampling PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                             ENVIRONMENT "FASTLLM_QWEN4_ENABLE_MTP=3" TIMEOUT 120)
        add_executable(cuda_mtp_gumbel_test test/basic/test_cuda_mtp_gumbel.cpp)
        target_link_libraries(cuda_mtp_gumbel_test PRIVATE fastllm)
        target_include_directories(cuda_mtp_gumbel_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_mtp_gumbel COMMAND cuda_mtp_gumbel_test)
        set_tests_properties(cuda_mtp_gumbel PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                             PASS_REGULAR_EXPRESSION "MTP Gumbel/rejection: PASS")
        add_executable(cuda_fp8_marlin_prepare_test test/basic/test_cuda_fp8_marlin_prepare.cu)
        target_link_libraries(cuda_fp8_marlin_prepare_test PRIVATE fastllm cublas)
        target_include_directories(cuda_fp8_marlin_prepare_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_fp8_marlin_prepare COMMAND cuda_fp8_marlin_prepare_test)
        set_tests_properties(cuda_fp8_marlin_prepare PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                             PASS_REGULAR_EXPRESSION "FP8 explicit Marlin preparation: PASS")
        if (HY4_CUDA_SOURCES)
            add_executable(hy4_dfly_sampling_test test/basic/test_hy4_dfly_sampling.cpp)
            target_link_libraries(hy4_dfly_sampling_test PRIVATE fastllm)
            target_include_directories(hy4_dfly_sampling_test PRIVATE src/models ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_compile_definitions(hy4_dfly_sampling_test PRIVATE FASTLLM_ENABLE_HY4_CUDA)
            add_test(NAME hy4_dfly_sampling COMMAND hy4_dfly_sampling_test)
            set_tests_properties(hy4_dfly_sampling PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
            add_executable(hy4_hybrid_pp_graph_test test/basic/test_hy4_hybrid_pp_graph.cpp)
            target_link_libraries(hy4_hybrid_pp_graph_test PRIVATE fastllm)
            target_include_directories(hy4_hybrid_pp_graph_test PRIVATE src/models ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_compile_definitions(hy4_hybrid_pp_graph_test PRIVATE FASTLLM_ENABLE_HY4_CUDA)
            add_test(NAME hy4_hybrid_pp_graph COMMAND hy4_hybrid_pp_graph_test)
            set_tests_properties(hy4_hybrid_pp_graph PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                PASS_REGULAR_EXPRESSION "PASS: HY4 two-stage graph replay" TIMEOUT 60)
        endif()

        add_executable(cuda_mtp_rejection_test test/basic/test_cuda_mtp_rejection.cpp)
        target_link_libraries(cuda_mtp_rejection_test PRIVATE fastllm)
        target_include_directories(cuda_mtp_rejection_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_mtp_rejection COMMAND cuda_mtp_rejection_test)
        set_tests_properties(cuda_mtp_rejection PROPERTIES LABELS "cuda" SKIP_RETURN_CODE 77)

        add_executable(qwen35_mtp_sample_row_test test/basic/test_qwen35_mtp_sample_row.cpp)
        target_link_libraries(qwen35_mtp_sample_row_test PRIVATE fastllm)
        add_test(NAME qwen35_mtp_sample_row COMMAND qwen35_mtp_sample_row_test)
        add_test(NAME qwen35_mtp_sample_row_moe COMMAND qwen35_mtp_sample_row_test --moe)
        add_test(NAME qwen35_mtp_sample_row_causal COMMAND qwen35_mtp_sample_row_test --causal)
        add_test(NAME qwen35_mtp_cache_rollback COMMAND qwen35_mtp_sample_row_test --rollback)
        add_test(NAME qwen35_mtp_paged_pool COMMAND qwen35_mtp_sample_row_test --paged-pool)
        set_tests_properties(qwen35_mtp_sample_row qwen35_mtp_sample_row_moe
                             qwen35_mtp_sample_row_causal qwen35_mtp_cache_rollback qwen35_mtp_paged_pool
                             PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(qwen35_mtp_sampling_test test/basic/test_qwen35_mtp_sampling.cpp)
        target_link_libraries(qwen35_mtp_sampling_test PRIVATE fastllm)
        add_test(NAME qwen35_mtp_sampling COMMAND qwen35_mtp_sampling_test)
        add_test(NAME qwen35_mtp_sampling_batch COMMAND qwen35_mtp_sampling_test --batch)
        set_tests_properties(qwen35_mtp_sampling qwen35_mtp_sampling_batch PROPERTIES
                             LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(qwen35_streaming_weights_test test/basic/test_qwen35_streaming_weights.cpp)
        target_link_libraries(qwen35_streaming_weights_test PRIVATE fastllm)
        add_test(NAME qwen35_streaming_tp_weights COMMAND qwen35_streaming_weights_test)
        add_test(NAME qwen35_streaming_single_gpu_weights COMMAND qwen35_streaming_weights_test --single)
        set_tests_properties(qwen35_streaming_tp_weights qwen35_streaming_single_gpu_weights
                             PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)

        add_executable(qwen4_streaming_weights_test test/basic/test_qwen4_streaming_weights.cpp)
        target_link_libraries(qwen4_streaming_weights_test PRIVATE fastllm)
        add_test(NAME qwen4_streaming_weights COMMAND qwen4_streaming_weights_test)
        set_tests_properties(qwen4_streaming_weights PROPERTIES
                             LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

        target_include_directories(regressionOps PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_include_directories(contextExtensionRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME context_extension_cuda COMMAND contextExtensionRegression --cuda)
        set_tests_properties(context_extension_cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
    endif()

    if (USE_CUDA AND NOT USE_ROCM)
        add_executable(cuda_iq2_r4_test test/basic/test_cuda_iq2_r4.cu)
        target_include_directories(cuda_iq2_r4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/devices/cuda)
        target_link_libraries(cuda_iq2_r4_test PRIVATE fastllm)
        add_test(NAME cuda_iq2_r4 COMMAND cuda_iq2_r4_test)
        set_tests_properties(cuda_iq2_r4 PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 120)

        add_executable(cuda_data_transfer_test test/basic/test_cuda_data_transfer.cpp)
        target_link_libraries(cuda_data_transfer_test PRIVATE fastllm)
        target_include_directories(cuda_data_transfer_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_data_transfer COMMAND cuda_data_transfer_test)
        set_tests_properties(cuda_data_transfer PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)

        add_executable(cuda_prefill_paths_test test/basic/test_cuda_prefill_paths.cpp)
        target_link_libraries(cuda_prefill_paths_test PRIVATE fastllm)
        target_include_directories(cuda_prefill_paths_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_prefill_gdn_long COMMAND cuda_prefill_paths_test gdn)
        add_test(NAME cuda_prefill_gdn_sm75 COMMAND cuda_prefill_paths_test gdn_sm75)
        add_test(NAME cuda_prefill_sparse_strides COMMAND cuda_prefill_paths_test sparse)
        set_tests_properties(cuda_prefill_gdn_long cuda_prefill_gdn_sm75 cuda_prefill_sparse_strides PROPERTIES
                             LABELS "cuda;triton" SKIP_RETURN_CODE 77)
        set_tests_properties(cuda_prefill_gdn_sm75 PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
        add_test(NAME cuda_prefill_gdn_large_fp32 COMMAND cuda_prefill_paths_test gdn_large_fp32)
        add_test(NAME cuda_prefill_gdn_large_fp16 COMMAND cuda_prefill_paths_test gdn_large_fp16)
        set_tests_properties(cuda_prefill_gdn_large_fp32 cuda_prefill_gdn_large_fp16 PROPERTIES
                             LABELS "cuda;triton;large_memory" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        if (NOT WIN32)
            add_executable(cuda_swiglu_fp8_test test/basic/test_cuda_swiglu_fp8.cpp)
            target_link_libraries(cuda_swiglu_fp8_test PRIVATE fastllm)
            target_include_directories(cuda_swiglu_fp8_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_swiglu_fp8 COMMAND cuda_swiglu_fp8_test)
            set_tests_properties(cuda_swiglu_fp8 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
        endif()

        add_executable(cuda_fp8_verify_test test/basic/test_cuda_fp8_verify.cpp)
        target_link_libraries(cuda_fp8_verify_test PRIVATE fastllm)
        target_include_directories(cuda_fp8_verify_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_fp8_verify COMMAND cuda_fp8_verify_test)
        set_tests_properties(cuda_fp8_verify PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
        add_test(NAME cuda_fp8_sm70_verify_graph COMMAND cuda_fp8_verify_test --sm70-graph)
        set_tests_properties(cuda_fp8_sm70_verify_graph PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
                             ENVIRONMENT "FASTLLM_CUDA_GRAPH=1")

        if (FASTLLM_CUTLASS_FP8_SM89_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.4")
            add_executable(cuda_fp8_perchannel_quant_test test/basic/test_cuda_fp8_perchannel_quant.cu)
            add_test(NAME cuda_fp8_perchannel_quant COMMAND cuda_fp8_perchannel_quant_test)
            set_tests_properties(cuda_fp8_perchannel_quant PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
            # The quantization test is independent of CUTLASS, but dispatch
            # requires the backend to be compiled, not just an SM89 target.
            if (NOT WIN32 AND FASTLLM_CUTLASS_FP8_SM89_BACKEND_ENABLED)
                add_executable(cuda_fp8_perchannel_dispatch_test test/basic/test_cuda_fp8_perchannel_dispatch.cpp)
                target_link_libraries(cuda_fp8_perchannel_dispatch_test PRIVATE fastllm)
                target_include_directories(cuda_fp8_perchannel_dispatch_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
                add_test(NAME cuda_fp8_perchannel_dispatch COMMAND cuda_fp8_perchannel_dispatch_test)
                set_tests_properties(cuda_fp8_perchannel_dispatch PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
            endif()
        endif()

        if (TARGET fastllm_naive_indexer_sm100)
            add_executable(naive_n05_indexer_sm100_test test/basic/test_naive_n05_indexer_sm100.cu
                ${FASTLLM_NAIVE_INDEXER_OBJECTS})
            set_target_properties(naive_n05_indexer_sm100_test PROPERTIES CUDA_STANDARD 17)
            target_link_libraries(naive_n05_indexer_sm100_test PRIVATE cuda)
            add_test(NAME naive_n05_indexer_sm100 COMMAND naive_n05_indexer_sm100_test)
            set_tests_properties(naive_n05_indexer_sm100 PROPERTIES LABELS cuda
                SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()

        if (FASTLLM_CUDA_SM90_SOURCES)
            add_executable(naive_n05_indexer_fp8_test test/basic/test_naive_n05_indexer_fp8.cu)
            target_link_libraries(naive_n05_indexer_fp8_test PRIVATE fastllm)
            add_test(NAME naive_n05_indexer_fp8 COMMAND naive_n05_indexer_fp8_test)
            set_tests_properties(naive_n05_indexer_fp8 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()

        # The native BF16-input FP8 backend is compiled with CUDA 12.8+.
        if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            add_executable(cuda_fp8_bf16_prefill_test test/basic/test_cuda_fp8_bf16_prefill.cu)
            target_link_libraries(cuda_fp8_bf16_prefill_test PRIVATE fastllm)
            add_test(NAME cuda_fp8_bf16_prefill COMMAND cuda_fp8_bf16_prefill_test)
            set_tests_properties(cuda_fp8_bf16_prefill PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()

        add_executable(cuda_fp8_cache_tp_test test/basic/test_cuda_fp8_cache_tp.cpp)
        target_link_libraries(cuda_fp8_cache_tp_test PRIVATE fastllm Threads::Threads)
        target_include_directories(cuda_fp8_cache_tp_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_fp8_cache_tp COMMAND cuda_fp8_cache_tp_test)
        set_tests_properties(cuda_fp8_cache_tp PROPERTIES
                             LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 30)

        add_executable(cuda_single_query_attention_test test/basic/test_cuda_single_query_attention.cpp)
        target_link_libraries(cuda_single_query_attention_test PRIVATE fastllm)
        target_include_directories(cuda_single_query_attention_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_single_query_attention COMMAND cuda_single_query_attention_test)
        set_tests_properties(cuda_single_query_attention PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)

        add_executable(glm5_next_dsa_test test/basic/test_glm5_next_dsa.cpp)
        target_link_libraries(glm5_next_dsa_test PRIVATE fastllm)
        target_include_directories(glm5_next_dsa_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME glm5_next_dsa COMMAND glm5_next_dsa_test)
        add_test(NAME glm5_next_dsa_mtp_rollback COMMAND glm5_next_dsa_test --rollback)
        add_test(NAME glm5_next_dsa_sm75_verify COMMAND glm5_next_dsa_test --sm75-verify)
        add_test(NAME glm5_next_dsa_hybrid_sm75 COMMAND glm5_next_dsa_test --hybrid-sm75)
        add_test(NAME glm5_next_hybrid_router COMMAND glm5_next_dsa_test --hybrid-router)
        add_test(NAME glm5_next_dsa_hybrid_kda COMMAND glm5_next_dsa_test --hybrid-kda)
        add_test(NAME glm5_next_dsa_hybrid_mla COMMAND glm5_next_dsa_test --hybrid-mla)
        add_test(NAME glm5_next_dsa_hybrid_prepare COMMAND glm5_next_dsa_test --hybrid-dsa-prepare)
        add_test(NAME glm5_next_hybrid_output COMMAND glm5_next_dsa_test --hybrid-output)
        add_test(NAME glm5_next_hybrid_graph COMMAND glm5_next_dsa_test --hybrid-graph)
        add_test(NAME glm5_next_hybrid_moe_post COMMAND glm5_next_dsa_test --hybrid-moe-post)
        set_tests_properties(glm5_next_dsa_hybrid_sm75 glm5_next_hybrid_router
            glm5_next_dsa_hybrid_kda glm5_next_dsa_hybrid_mla glm5_next_dsa_hybrid_prepare
            glm5_next_hybrid_output glm5_next_hybrid_graph glm5_next_hybrid_moe_post
            PROPERTIES LABELS "cuda;hybrid" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        set_tests_properties(glm5_next_dsa_sm75_verify PROPERTIES LABELS "cuda;mtp"
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(glm5_next_tp_stream_test test/basic/test_glm5_next_tp_stream.cpp)
        target_link_libraries(glm5_next_tp_stream_test PRIVATE fastllm)
        target_include_directories(glm5_next_tp_stream_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME glm5_next_tp_stream COMMAND glm5_next_tp_stream_test)
        set_tests_properties(glm5_next_tp_stream PROPERTIES LABELS "cuda;tp;mtp"
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)
        set_tests_properties(glm5_next_dsa_mtp_rollback PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE TIMEOUT 180 PASS_REGULAR_EXPRESSION "PASS GLM DSA MTP rollback on all CUDA devices")
        set_tests_properties(glm5_next_dsa PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(glm5_next_flashinfer_test test/basic/test_glm5_next_flashinfer.cpp)
        target_link_libraries(glm5_next_flashinfer_test PRIVATE fastllm)
        target_include_directories(glm5_next_flashinfer_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if (FASTLLM_GLM53_FLASHINFER_SM120_ENABLED)
            target_compile_definitions(glm5_next_flashinfer_test PRIVATE FASTLLM_ENABLE_GLM53_FLASHINFER_SM120)
        endif()
        add_test(NAME glm5_next_flashinfer COMMAND glm5_next_flashinfer_test)
        set_tests_properties(glm5_next_flashinfer PROPERTIES
            LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(glm5_next_mla_prefill_test test/basic/test_glm5_next_mla_prefill.cpp)
        target_link_libraries(glm5_next_mla_prefill_test PRIVATE fastllm)
        target_include_directories(glm5_next_mla_prefill_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME glm5_next_mla_prefill COMMAND glm5_next_mla_prefill_test)
        set_tests_properties(glm5_next_mla_prefill PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(cuda_matmul_single_rows_test test/basic/test_cuda_matmul_single_rows.cpp)
        target_link_libraries(cuda_matmul_single_rows_test PRIVATE fastllm)
        target_include_directories(cuda_matmul_single_rows_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_matmul_single_rows COMMAND cuda_matmul_single_rows_test)
        set_tests_properties(cuda_matmul_single_rows PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        if (NOT WIN32)
            add_executable(cuda_paged_sm70_small_t_test test/basic/test_cuda_paged_sm70_small_t.cpp)
            target_link_libraries(cuda_paged_sm70_small_t_test PRIVATE fastllm)
            target_include_directories(cuda_paged_sm70_small_t_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_paged_sm70_verify_graph COMMAND cuda_paged_sm70_small_t_test --sm70-graph)
            set_tests_properties(cuda_paged_sm70_verify_graph PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 180)

            add_executable(cuda_paged_fragmented_attention_test test/basic/test_cuda_paged_fragmented_attention.cpp)
            target_link_libraries(cuda_paged_fragmented_attention_test PRIVATE fastllm)
            target_include_directories(cuda_paged_fragmented_attention_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_paged_fragmented_attention COMMAND cuda_paged_fragmented_attention_test)
            add_test(NAME cuda_paged_fragmented_attention_long COMMAND cuda_paged_fragmented_attention_test --long)
            set_tests_properties(cuda_paged_fragmented_attention cuda_paged_fragmented_attention_long PROPERTIES
                                 LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
        endif()

        add_executable(cuda_memory_reservation_test test/basic/test_cuda_memory_reservation.cpp)
        target_link_libraries(cuda_memory_reservation_test PRIVATE fastllm)
        target_include_directories(cuda_memory_reservation_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_memory_reservation cuda_memory_reservation_test "PASS: CUDA memory reservation" 180)
        set_tests_properties(cuda_memory_reservation PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

        add_executable(cuda_graph_workspace_test test/basic/test_cuda_graph_workspace.cpp)
        target_link_libraries(cuda_graph_workspace_test PRIVATE fastllm)
        target_include_directories(cuda_graph_workspace_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_graph_workspace cuda_graph_workspace_test "PASS: graph workspace" 180)
        set_tests_properties(cuda_graph_workspace PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        fastllm_add_checked_test(cuda_graph_workspace_reserved cuda_graph_workspace_test "PASS: graph workspace" 180 --reservation)
        set_tests_properties(cuda_graph_workspace_reserved PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

        add_executable(cuda_graph_scratch_group_test test/basic/test_cuda_graph_scratch_group.cu)
        target_link_libraries(cuda_graph_scratch_group_test PRIVATE fastllm)
        set_target_properties(cuda_graph_scratch_group_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_graph_scratch_group COMMAND cuda_graph_scratch_group_test)
        set_tests_properties(cuda_graph_scratch_group PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180)

        if (UNIX AND NOT APPLE AND NOT USE_ROCM)
            add_executable(cuda_graph_oom_test test/basic/test_cuda_graph_oom.cpp)
            target_link_libraries(cuda_graph_oom_test PRIVATE fastllm)
            target_include_directories(cuda_graph_oom_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_link_options(cuda_graph_oom_test PRIVATE "-Wl,--wrap=cudaGraphInstantiate")
            fastllm_add_checked_test(cuda_graph_oom cuda_graph_oom_test "PASS: graph OOM" 180)
            set_tests_properties(cuda_graph_oom PROPERTIES LABELS "cuda;multigpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        endif()

        add_executable(cuda_masked_attention_test test/basic/test_cuda_masked_attention.cpp)
        target_link_libraries(cuda_masked_attention_test PRIVATE fastllm)
        target_include_directories(cuda_masked_attention_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_masked_attention COMMAND cuda_masked_attention_test)
        set_tests_properties(cuda_masked_attention PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 180)

        add_executable(cuda_qwen4_gdn_sequence_test test/basic/test_cuda_qwen4_gdn_sequence.cpp)
        target_link_libraries(cuda_qwen4_gdn_sequence_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_gdn_sequence_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_qwen4_gdn_sequence COMMAND cuda_qwen4_gdn_sequence_test)
        set_tests_properties(cuda_qwen4_gdn_sequence PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 180)

        add_executable(cuda_qwen4_attention_fusion_test test/basic/test_cuda_qwen4_attention_fusion.cpp)
        target_link_libraries(cuda_qwen4_attention_fusion_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_attention_fusion_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_qwen4_attention_fusion COMMAND cuda_qwen4_attention_fusion_test)
        set_tests_properties(cuda_qwen4_attention_fusion PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(cuda_peer_event_test test/basic/test_cuda_peer_event.cu)
        target_link_libraries(cuda_peer_event_test PRIVATE fastllm)
        add_test(NAME cuda_peer_event COMMAND cuda_peer_event_test 2 0)
        add_test(NAME cuda_peer_event_tp8 COMMAND cuda_peer_event_test 8 0)
        add_test(NAME cuda_peer_event_offset COMMAND cuda_peer_event_test 2 1)
        set_tests_properties(cuda_peer_event cuda_peer_event_tp8 cuda_peer_event_offset
            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        add_executable(naive_n05_speculative_bench tools/naive_n05_speculative_bench.cpp)
        target_link_libraries(naive_n05_speculative_bench PRIVATE fastllm)
        add_executable(naive_n05_draft_test test/basic/test_naive_n05_draft.cpp)
        target_link_libraries(naive_n05_draft_test PRIVATE fastllm)
        target_include_directories(naive_n05_draft_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_executable(naive_n05_draft_ops_test test/basic/test_naive_n05_draft_ops.cpp)
        target_link_libraries(naive_n05_draft_ops_test PRIVATE fastllm)
        target_include_directories(naive_n05_draft_ops_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_draft_ops COMMAND naive_n05_draft_ops_test)
        set_tests_properties(naive_n05_draft_ops PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 150)
        add_executable(naive_n05_draft_fusion_test test/basic/test_naive_n05_draft_fusion.cpp)
        target_link_libraries(naive_n05_draft_fusion_test PRIVATE fastllm)
        if (TARGET fastllm_draft_fused OR FASTLLM_CUDA_SM120_SOURCES)
            target_compile_definitions(naive_n05_draft_fusion_test PRIVATE FASTLLM_ENABLE_DRAFT_FUSED)
        endif()
        target_include_directories(naive_n05_draft_fusion_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_draft_fusion COMMAND naive_n05_draft_fusion_test)
        set_tests_properties(naive_n05_draft_fusion PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(naive_n05_draft_kv_test test/basic/test_naive_n05_draft_kv.cpp)
        target_link_libraries(naive_n05_draft_kv_test PRIVATE fastllm)
        target_include_directories(naive_n05_draft_kv_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_draft_kv COMMAND naive_n05_draft_kv_test)
        set_tests_properties(naive_n05_draft_kv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(naive_n05_rope_cache_test test/basic/test_naive_n05_rope_cache.cpp)
        target_link_libraries(naive_n05_rope_cache_test PRIVATE fastllm)
        target_include_directories(naive_n05_rope_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_rope_cache COMMAND naive_n05_rope_cache_test)
        set_tests_properties(naive_n05_rope_cache PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(naive_n05_swa_verify_test test/basic/test_cuda_naive_swa_verify.cu)
        target_link_libraries(naive_n05_swa_verify_test PRIVATE fastllm)
        add_test(NAME naive_n05_swa_verify COMMAND naive_n05_swa_verify_test)
        set_tests_properties(naive_n05_swa_verify PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        if (NOT USE_ROCM)
            if (TARGET fastllm_shared_flex_sm103)
                add_executable(naive_n05_owner_down_test test/basic/test_cuda_naive_owner_down.cu)
                set_target_properties(naive_n05_owner_down_test PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17)
                target_include_directories(naive_n05_owner_down_test BEFORE PRIVATE
                    third_party/deep_gemm_blackwell/include ${FASTLLM_CUTLASS_DIR}/include)
                target_compile_options(naive_n05_owner_down_test PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_103a,code=sm_103a>
                    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
                target_compile_definitions(naive_n05_owner_down_test PRIVATE FM_RELAXED_MAILBOX=1)
                target_link_libraries(naive_n05_owner_down_test PRIVATE cuda)
                add_test(NAME naive_n05_owner_down COMMAND naive_n05_owner_down_test)
                set_tests_properties(naive_n05_owner_down PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
                add_executable(naive_n05_block128_gate_test test/basic/test_cuda_naive_block128_gate.cu)
                set_target_properties(naive_n05_block128_gate_test PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17)
                target_include_directories(naive_n05_block128_gate_test BEFORE PRIVATE
                    third_party/deep_gemm_blackwell/include ${FASTLLM_CUTLASS_DIR}/include)
                target_compile_options(naive_n05_block128_gate_test PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_103a,code=sm_103a>
                    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
                target_compile_definitions(naive_n05_block128_gate_test PRIVATE FM_RELAXED_MAILBOX=1)
                target_link_libraries(naive_n05_block128_gate_test PRIVATE cuda)
                add_test(NAME naive_n05_block128_gate COMMAND naive_n05_block128_gate_test)
                set_tests_properties(naive_n05_block128_gate PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
                add_executable(naive_n05_flex_mxfp4_test test/basic/test_cuda_shared_flex_mxfp4.cu
                    $<TARGET_OBJECTS:fastllm_shared_flex_sm103>)
                set_target_properties(naive_n05_flex_mxfp4_test PROPERTIES CUDA_ARCHITECTURES OFF)
                target_compile_options(naive_n05_flex_mxfp4_test PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_103a,code=sm_103a>)
                target_compile_definitions(naive_n05_flex_mxfp4_test PRIVATE FASTLLM_ENABLE_NAIVE_FLEX_SM103)
                target_link_libraries(naive_n05_flex_mxfp4_test PRIVATE cuda Threads::Threads)
                add_test(NAME naive_n05_flex_mxfp4 COMMAND naive_n05_flex_mxfp4_test)
                set_tests_properties(naive_n05_flex_mxfp4 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
                add_executable(naive_n05_moe_batch_test test/basic/test_cuda_naive_moe_batch.cu)
                set_target_properties(naive_n05_moe_batch_test PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17)
                target_include_directories(naive_n05_moe_batch_test BEFORE PRIVATE
                    third_party/deep_gemm_blackwell/include ${FASTLLM_CUTLASS_DIR}/include)
                target_compile_options(naive_n05_moe_batch_test PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_103a,code=sm_103a>
                    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
                target_compile_definitions(naive_n05_moe_batch_test PRIVATE FM_RELAXED_MAILBOX=1)
                target_link_libraries(naive_n05_moe_batch_test PRIVATE cuda Threads::Threads)
                add_test(NAME naive_n05_moe_batch COMMAND naive_n05_moe_batch_test)
                add_test(NAME naive_n05_moe_batch_borrowed COMMAND naive_n05_moe_batch_test borrowed)
                add_test(NAME naive_n05_moe_batch_mixed COMMAND naive_n05_moe_batch_test mixed)
                add_test(NAME naive_n05_moe_batch_prepared COMMAND naive_n05_moe_batch_test prepared)
                add_test(NAME naive_n05_moe_batch_transitions COMMAND naive_n05_moe_batch_test stress)
                set_tests_properties(naive_n05_moe_batch naive_n05_moe_batch_borrowed naive_n05_moe_batch_mixed naive_n05_moe_batch_prepared naive_n05_moe_batch_transitions
                    PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
            endif()
            add_executable(naive_n05_prepared_router_test test/basic/test_cuda_naive_prepared_router.cu)
            target_link_libraries(naive_n05_prepared_router_test PRIVATE fastllm)
            add_test(NAME naive_n05_prepared_router COMMAND naive_n05_prepared_router_test)
            set_tests_properties(naive_n05_prepared_router PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            add_executable(naive_n05_swa_admission_test test/basic/test_cuda_naive_swa_admission.cu)
            target_link_libraries(naive_n05_swa_admission_test PRIVATE fastllm)
            add_test(NAME naive_n05_swa_admission COMMAND naive_n05_swa_admission_test)
            set_tests_properties(naive_n05_swa_admission PROPERTIES LABELS cuda TIMEOUT 60)
            add_executable(naive_n05_swa_output_test test/basic/test_cuda_naive_swa_output.cpp
                test/basic/test_cuda_naive_swa_output_mailbox.cu)
            target_link_libraries(naive_n05_swa_output_test PRIVATE fastllm)
            target_include_directories(naive_n05_swa_output_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME naive_n05_swa_output COMMAND naive_n05_swa_output_test)
            add_test(NAME naive_n05_swa_output_disabled COMMAND naive_n05_swa_output_test --disabled)
            add_test(NAME naive_n05_swa_output_mma COMMAND naive_n05_swa_output_test --mma)
            add_test(NAME naive_n05_swa_output_mma_disabled COMMAND naive_n05_swa_output_test --mma --disabled)
            set_tests_properties(naive_n05_swa_output naive_n05_swa_output_disabled
                naive_n05_swa_output_mma naive_n05_swa_output_mma_disabled PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 480)
            if (FASTLLM_NAIVE_SM90_ENABLED)
                add_executable(naive_n05_hopper_verify_test test/basic/test_cuda_naive_hopper_verify.cpp)
                target_link_libraries(naive_n05_hopper_verify_test PRIVATE fastllm)
                target_include_directories(naive_n05_hopper_verify_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
                add_test(NAME naive_n05_hopper_verify COMMAND naive_n05_hopper_verify_test)
                set_tests_properties(naive_n05_hopper_verify PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            endif()
            add_executable(naive_n05_swa_verify_layer_test test/basic/test_cuda_naive_swa_verify_layer.cpp)
            target_link_libraries(naive_n05_swa_verify_layer_test PRIVATE fastllm)
            target_include_directories(naive_n05_swa_verify_layer_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME naive_n05_swa_verify_layer COMMAND naive_n05_swa_verify_layer_test)
            add_test(NAME naive_n05_swa_verify_layer_disabled COMMAND naive_n05_swa_verify_layer_test --disabled)
            add_test(NAME naive_n05_swa_verify_layer_qkv_disabled COMMAND naive_n05_swa_verify_layer_test --qkv-disabled)
            add_test(NAME naive_n05_swa_verify_layer_core_disabled COMMAND naive_n05_swa_verify_layer_test --core-disabled)
            set_tests_properties(naive_n05_swa_verify_layer naive_n05_swa_verify_layer_disabled
                naive_n05_swa_verify_layer_qkv_disabled naive_n05_swa_verify_layer_core_disabled PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 480)
            if (TARGET fastllm_mxfp8_linear_sm103)
                add_test(NAME naive_n05_swa_verify_mxfp8 COMMAND naive_n05_swa_verify_layer_test --mxfp8)
                add_test(NAME naive_n05_swa_verify_fp8_kv COMMAND naive_n05_swa_verify_layer_test --mxfp8 --fp8-kv)
                set_tests_properties(naive_n05_swa_verify_mxfp8 naive_n05_swa_verify_fp8_kv PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            endif()
            add_executable(naive_n05_swa_layer_test test/basic/test_cuda_naive_swa_layer.cpp)
            target_link_libraries(naive_n05_swa_layer_test PRIVATE fastllm)
            target_include_directories(naive_n05_swa_layer_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME naive_n05_swa_layer COMMAND naive_n05_swa_layer_test)
            if (TARGET fastllm_mxfp8_linear_sm103)
                add_test(NAME naive_n05_swa_output_mxfp8 COMMAND naive_n05_swa_output_test --mxfp8)
                add_test(NAME naive_n05_swa_layer_mxfp8 COMMAND naive_n05_swa_layer_test --mxfp8)
                set_tests_properties(naive_n05_swa_layer_mxfp8 naive_n05_swa_output_mxfp8 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            endif()
            add_test(NAME naive_n05_swa_layer_disabled COMMAND naive_n05_swa_layer_test --disabled)
            set_tests_properties(naive_n05_swa_layer naive_n05_swa_layer_disabled PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
        endif()
        if (FASTLLM_CUDA_SM120_SOURCES)
            add_executable(sm120_ep8_verify_test test/basic/test_sm120_ep8_verify.cpp)
            target_link_libraries(sm120_ep8_verify_test PRIVATE fastllm)
            target_include_directories(sm120_ep8_verify_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME sm120_ep8_verify COMMAND sm120_ep8_verify_test)
            set_tests_properties(sm120_ep8_verify PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)
        endif()
        if ("src/devices/cuda/models/naive-n05-qkv.cu" IN_LIST FASTLLM_CUDA_SM90_SOURCES OR
            "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR FASTLLM_CUDA_SM120_SOURCES)
            add_executable(naive_n05_qkv_test test/basic/test_cuda_naive_qkv.cu)
            target_link_libraries(naive_n05_qkv_test PRIVATE fastllm)
            if (FASTLLM_NAIVE_SM90_ENABLED)
                target_compile_definitions(naive_n05_qkv_test PRIVATE FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY)
            endif()
            add_test(NAME naive_n05_qkv COMMAND naive_n05_qkv_test)
            add_test(NAME naive_n05_packed_swa_verify COMMAND naive_n05_qkv_test --packed-swa)
            add_test(NAME naive_n05_swa_qkv_attention COMMAND naive_n05_qkv_test --attention)
            add_test(NAME naive_n05_swa_qkv_attention_disabled COMMAND naive_n05_qkv_test --attention-disabled)
            add_test(NAME naive_n05_swa_qkv_attention_core_disabled COMMAND naive_n05_qkv_test --attention-core-disabled)
            set_tests_properties(naive_n05_qkv naive_n05_packed_swa_verify naive_n05_swa_qkv_attention
                naive_n05_swa_qkv_attention_disabled naive_n05_swa_qkv_attention_core_disabled
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()
        add_executable(naive_n05_logits_test test/basic/test_naive_n05_logits.cpp)
        target_link_libraries(naive_n05_logits_test PRIVATE fastllm)
        target_include_directories(naive_n05_logits_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_logits COMMAND naive_n05_logits_test)
        set_tests_properties(naive_n05_logits PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 150)
        add_executable(naive_n05_attention_test test/basic/test_naive_n05_attention.cpp)
        target_link_libraries(naive_n05_attention_test PRIVATE fastllm)
        target_include_directories(naive_n05_attention_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_attention COMMAND naive_n05_attention_test)
        set_tests_properties(naive_n05_attention PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(naive_n05_dsa_front_test test/basic/test_naive_n05_dsa_front.cpp)
        target_link_libraries(naive_n05_dsa_front_test PRIVATE fastllm)
        target_include_directories(naive_n05_dsa_front_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_dsa_front COMMAND naive_n05_dsa_front_test)
        set_tests_properties(naive_n05_dsa_front PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_executable(naive_n05_dsa_split_test test/basic/test_naive_n05_dsa_split.cpp)
        target_link_libraries(naive_n05_dsa_split_test PRIVATE fastllm)
        target_include_directories(naive_n05_dsa_split_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_dsa_split COMMAND naive_n05_dsa_split_test)
        set_tests_properties(naive_n05_dsa_split PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(naive_n05_topk_fused_test test/basic/test_naive_n05_topk_fused.cu)
        set_target_properties(naive_n05_topk_fused_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(naive_n05_topk_fused naive_n05_topk_fused_test
            "PASS: exact fused TopK" 120)
        set_tests_properties(naive_n05_topk_fused PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(naive_n05_topk_threshold_test test/basic/test_naive_n05_topk_threshold.cpp)
        target_link_libraries(naive_n05_topk_threshold_test PRIVATE fastllm)
        target_include_directories(naive_n05_topk_threshold_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(naive_n05_topk_threshold naive_n05_topk_threshold_test
            "PASS: exact TopK" 120)
        set_tests_properties(naive_n05_topk_threshold PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(naive_n05_prefill_split_test test/basic/test_naive_n05_prefill_split.cu)
        set_target_properties(naive_n05_prefill_split_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(naive_n05_prefill_split naive_n05_prefill_split_test
            "PASS: split prefill attention" 120)
        set_tests_properties(naive_n05_prefill_split PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(naive_n05_swa_query_test test/basic/test_naive_n05_swa_query.cu)
        set_target_properties(naive_n05_swa_query_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(naive_n05_swa_query naive_n05_swa_query_test
            "PASS: exact SWA query reuse" 120)
        set_tests_properties(naive_n05_swa_query PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(naive_n05_prefill_test test/basic/test_naive_n05_prefill.cpp)
        target_link_libraries(naive_n05_prefill_test PRIVATE fastllm)
        target_include_directories(naive_n05_prefill_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_prefill COMMAND naive_n05_prefill_test)
        set_tests_properties(naive_n05_prefill PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(naive_n05_prefix_cache_test test/basic/test_naive_n05_prefix_cache.cpp)
        target_link_libraries(naive_n05_prefix_cache_test PRIVATE fastllm_tools)
        add_test(NAME naive_n05_prefix_cache COMMAND naive_n05_prefix_cache_test)
        set_tests_properties(naive_n05_prefix_cache PROPERTIES TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PREFIX CACHE PASS")

        add_executable(cuda_decode_sampling_test test/basic/test_cuda_decode_sampling.cpp)
        find_library(FASTLLM_TEST_CUDART cudart HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
        target_link_libraries(cuda_decode_sampling_test PRIVATE fastllm_tools ${FASTLLM_TEST_CUDART})
        target_include_directories(cuda_decode_sampling_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_compile_definitions(cuda_decode_sampling_test PRIVATE FASTLLM_TEST_DECODE_SAMPLING_HOOKS)
            target_link_libraries(cuda_decode_sampling_test PRIVATE ${CMAKE_DL_LIBS})
            set_target_properties(cuda_decode_sampling_test PROPERTIES ENABLE_EXPORTS ON)
        endif()
        fastllm_add_checked_test(cuda_decode_sampling cuda_decode_sampling_test "CUDA DECODE SAMPLING PASS" 120)
        set_tests_properties(cuda_decode_sampling PROPERTIES RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_decode_sampling_large_vocab cuda_decode_sampling_test
            "CUDA DECODE SAMPLING PASS" 120 152577)
        set_tests_properties(cuda_decode_sampling_large_vocab PROPERTIES RUN_SERIAL TRUE)

        add_executable(cuda_decode_linear_test test/basic/test_cuda_decode_linear.cpp)
        target_link_libraries(cuda_decode_linear_test PRIVATE fastllm ${FASTLLM_TEST_CUDART})
        target_include_directories(cuda_decode_linear_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_decode_linear COMMAND cuda_decode_linear_test)
        set_tests_properties(cuda_decode_linear PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "DECODE LINEAR PASS")

        add_executable(naive_moe_placement_test tests/naive_moe_placement_test.cpp)
        target_link_libraries(naive_moe_placement_test PRIVATE fastllm_tools ${FASTLLM_TEST_CUDART})
        target_include_directories(naive_moe_placement_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(naive_moe_placement_host naive_moe_placement_test "PLACEMENT_PASS serial-cuda" 120)
        if (TARGET fastllm_shared_flex_sm103)
            fastllm_add_checked_test(naive_moe_placement_sm103_tp8 naive_moe_placement_test "PLACEMENT_PASS cache-disabled" 120 --sm103-tp8)
            set_tests_properties(naive_moe_placement_sm103_tp8 PROPERTIES RUN_SERIAL TRUE)
        endif()
        if (TARGET fastllm_mimo_ep8_mega)
            add_executable(naive_mxfp4_tp8_stage_test test/basic/test_naive_mxfp4_tp8_stage.cpp)
            target_include_directories(naive_mxfp4_tp8_stage_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_link_libraries(naive_mxfp4_tp8_stage_test PRIVATE fastllm_tools ${FASTLLM_TEST_CUDART})
            add_test(NAME naive_mxfp4_tp8_stage COMMAND naive_mxfp4_tp8_stage_test)
            set_tests_properties(naive_mxfp4_tp8_stage PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 60)
        endif()
        add_executable(naive_n05_serving_metadata_test test/basic/test_naive_n05_serving_metadata.cpp)
        target_link_libraries(naive_n05_serving_metadata_test PRIVATE fastllm_tools)
        target_include_directories(naive_n05_serving_metadata_test PRIVATE src/models ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(naive_n05_serving_metadata naive_n05_serving_metadata_test "SERVING METADATA PASS" 120)
        set_tests_properties(naive_n05_serving_metadata PROPERTIES ENVIRONMENT "FASTLLM_CUDA_GRAPH=1")

        add_executable(naive_n05_tp_model_test test/basic/test_naive_n05_tp_model.cpp)
        target_link_libraries(naive_n05_tp_model_test PRIVATE fastllm fastkv)
        target_include_directories(naive_n05_tp_model_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_tp_model COMMAND naive_n05_tp_model_test)
        add_test(NAME naive_n05_tp_model_2 COMMAND naive_n05_tp_model_test 2)
        add_test(NAME naive_n05_tp_model_4 COMMAND naive_n05_tp_model_test 4)
        foreach(NAIVE_DP_WORLD 4 8)
            foreach(NAIVE_DP_GROUPS 2 4)
                foreach(NAIVE_DP_KV bf16 fp8)
                    foreach(NAIVE_DP_MODE attention_dp attention_dp_verify attention_dp_pool)
                        add_test(NAME naive_n05_${NAIVE_DP_MODE}_${NAIVE_DP_WORLD}_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                            COMMAND naive_n05_tp_model_test ${NAIVE_DP_WORLD} ${NAIVE_DP_MODE} ${NAIVE_DP_GROUPS} ${NAIVE_DP_KV})
                        set_tests_properties(naive_n05_${NAIVE_DP_MODE}_${NAIVE_DP_WORLD}_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                            PASS_REGULAR_EXPRESSION "ATTENTION DP.*PASS")
                    endforeach()
                endforeach()
            endforeach()
        endforeach()
        foreach(NAIVE_RESTART_DP 1 2 8)
            foreach(NAIVE_RESTART_KV bf16 fp8)
                add_test(NAME naive_n05_paged_cache_restart_${NAIVE_RESTART_DP}_${NAIVE_RESTART_KV}
                    COMMAND naive_n05_tp_model_test 8 paged_cache_restart ${NAIVE_RESTART_DP} ${NAIVE_RESTART_KV})
                set_tests_properties(naive_n05_paged_cache_restart_${NAIVE_RESTART_DP}_${NAIVE_RESTART_KV}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "PAGED CACHE RESTART PASS")
            endforeach()
        endforeach()
        foreach(variant plain draft)
            add_test(NAME naive_n05_attention_dp_l2_${variant}
                COMMAND naive_n05_tp_model_test 8 attention_dp_prefix 2 ${variant} l2)
            set_tests_properties(naive_n05_attention_dp_l2_${variant} PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE)
        endforeach()
        foreach(NAIVE_DP_EXTRA indexer kvmem admission prefix)
            if(NAIVE_DP_EXTRA STREQUAL "indexer" OR NAIVE_DP_EXTRA STREQUAL "kvmem")
                set(NAIVE_DP_VARIANTS eager graph)
            elseif(NAIVE_DP_EXTRA STREQUAL "admission")
                set(NAIVE_DP_VARIANTS single batch chunked)
            else()
                set(NAIVE_DP_VARIANTS plain draft)
            endif()
            foreach(NAIVE_DP_VARIANT ${NAIVE_DP_VARIANTS})
                add_test(NAME naive_n05_attention_dp_${NAIVE_DP_EXTRA}_${NAIVE_DP_VARIANT}
                    COMMAND naive_n05_tp_model_test 8 attention_dp_${NAIVE_DP_EXTRA} 2 ${NAIVE_DP_VARIANT})
                set_tests_properties(naive_n05_attention_dp_${NAIVE_DP_EXTRA}_${NAIVE_DP_VARIANT}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP.*PASS")
            endforeach()
        endforeach()
        add_test(NAME naive_n05_attention_dp_8_8 COMMAND naive_n05_tp_model_test 8 attention_dp 8 fp8)
        set_tests_properties(naive_n05_attention_dp_8_8
            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "ATTENTION DP.*PASS")
        foreach(NAIVE_DP_DRAFT 3 5 7)
            foreach(NAIVE_DP_SAMPLING greedy sample)
                add_test(NAME naive_n05_attention_dp_dspark_${NAIVE_DP_DRAFT}_${NAIVE_DP_SAMPLING}
                    COMMAND naive_n05_tp_model_test 8 attention_dp_dspark 2 ${NAIVE_DP_DRAFT} ${NAIVE_DP_SAMPLING})
                set_tests_properties(naive_n05_attention_dp_dspark_${NAIVE_DP_DRAFT}_${NAIVE_DP_SAMPLING}
                    PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "ATTENTION DP DSPARK PASS")
            endforeach()
        endforeach()
        set_tests_properties(naive_n05_tp_model naive_n05_tp_model_2 naive_n05_tp_model_4
            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "MODEL SMOKE PASS")

        foreach(NAIVE_VERIFY_RANKS 1 2 4 8)
            add_test(NAME naive_n05_verify_${NAIVE_VERIFY_RANKS}
                COMMAND naive_n05_tp_model_test ${NAIVE_VERIFY_RANKS} verify)
            set_tests_properties(naive_n05_verify_${NAIVE_VERIFY_RANKS}
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "VERIFY BLOCK PASS")
        endforeach()

        foreach(NAIVE_VERIFY_RANKS 1 8)
            add_test(NAME naive_n05_verify_packed_${NAIVE_VERIFY_RANKS}
                COMMAND naive_n05_tp_model_test ${NAIVE_VERIFY_RANKS} verify packed)
            set_tests_properties(naive_n05_verify_packed_${NAIVE_VERIFY_RANKS}
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "VERIFY BLOCK PASS")
        endforeach()
        add_test(NAME naive_n05_verify_allreduce COMMAND naive_n05_tp_model_test 8 reduce_rows)
        set_tests_properties(naive_n05_verify_allreduce
            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "ROW ALLREDUCE PASS")
        foreach(NAIVE_REDUCE_CHUNK_RANKS 2 4 8)
            add_test(NAME naive_n05_verify_allreduce_chunks_${NAIVE_REDUCE_CHUNK_RANKS}
                COMMAND naive_n05_tp_model_test ${NAIVE_REDUCE_CHUNK_RANKS} reduce_chunks)
            set_tests_properties(naive_n05_verify_allreduce_chunks_${NAIVE_REDUCE_CHUNK_RANKS}
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                ENVIRONMENT "FASTLLM_CUDA_CUSTOM_ALLREDUCE=1"
                PASS_REGULAR_EXPRESSION "CHUNKED ROW ALLREDUCE PASS")
        endforeach()
        foreach(NAIVE_SELECTION_RANKS 2 4 8)
            add_test(NAME naive_n05_verify_selection_${NAIVE_SELECTION_RANKS}
                COMMAND naive_n05_tp_model_test ${NAIVE_SELECTION_RANKS} selection)
            set_tests_properties(naive_n05_verify_selection_${NAIVE_SELECTION_RANKS}
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "VERIFY SELECTION PASS")
        endforeach()
        add_test(NAME naive_n05_draft_head COMMAND naive_n05_tp_model_test 8 head)
        set_tests_properties(naive_n05_draft_head
            PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "HEAD PASS")

        # Failure injection interposes the shared library's graph entry points.
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            add_executable(naive_n05_verify_graph_test test/basic/test_naive_n05_tp_model.cpp)
            target_compile_definitions(naive_n05_verify_graph_test PRIVATE FASTLLM_TEST_VERIFY_GRAPH_HOOKS)
            add_test(NAME naive_n05_scheduled_draft_prefill
                COMMAND naive_n05_verify_graph_test 2 draft_prefill_batch fp8 gpu_context chunked)
            set_tests_properties(naive_n05_scheduled_draft_prefill
                PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
            foreach(NAIVE_DP_GRAPH_MODE indexer kvmem)
                add_test(NAME naive_n05_attention_dp_capture_${NAIVE_DP_GRAPH_MODE}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_${NAIVE_DP_GRAPH_MODE} 2 graph)
                set_tests_properties(naive_n05_attention_dp_capture_${NAIVE_DP_GRAPH_MODE}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP.*PASS")
            endforeach()
            add_test(NAME naive_n05_attention_dp_capture_prefix
                COMMAND naive_n05_verify_graph_test 8 attention_dp_prefix 2 draft kvmem)
            set_tests_properties(naive_n05_attention_dp_capture_prefix
                PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP.*PASS")

            foreach(NAIVE_DP_REJECTION_MODE sample sample_topk)
                add_test(NAME naive_n05_attention_dp_rejection_${NAIVE_DP_REJECTION_MODE}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_dspark 2 3 ${NAIVE_DP_REJECTION_MODE})
                set_tests_properties(naive_n05_attention_dp_rejection_${NAIVE_DP_REJECTION_MODE}
                    PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP DSPARK PASS")
            endforeach()

            add_executable(naive_n05_tp_graph_test test/basic/test_naive_n05_tp_graph.cpp)
            target_link_libraries(naive_n05_tp_graph_test PRIVATE
                fastllm_tools ${FASTLLM_TEST_CUDART} ${CMAKE_DL_LIBS})
            set_target_properties(naive_n05_tp_graph_test PROPERTIES
                ENABLE_EXPORTS ON LINKER_LANGUAGE CUDA)
            target_include_directories(naive_n05_tp_graph_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_link_libraries(naive_n05_verify_graph_test PRIVATE
                fastllm_tools fastkv ${FASTLLM_TEST_CUDART} ${CMAKE_DL_LIBS})
            set_target_properties(naive_n05_verify_graph_test PROPERTIES ENABLE_EXPORTS ON LINKER_LANGUAGE CUDA)
            target_include_directories(naive_n05_verify_graph_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            foreach(NAIVE_SPARSE_KV_TYPE bf16 fp8)
                add_test(NAME naive_n05_kvmem_${NAIVE_SPARSE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 4 kvmem ${NAIVE_SPARSE_KV_TYPE})
                set_tests_properties(naive_n05_kvmem_${NAIVE_SPARSE_KV_TYPE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "KVMEM MODEL PASS")
                add_test(NAME naive_n05_kvmem_transition_${NAIVE_SPARSE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 4 serving_kvmem_transition ${NAIVE_SPARSE_KV_TYPE} context_shard fp8)
                set_tests_properties(naive_n05_kvmem_transition_${NAIVE_SPARSE_KV_TYPE} PROPERTIES
                    LABELS cuda RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "SERVING PAGE GROWTH PASS"
                    ENVIRONMENT "FASTLLM_CUDA_GRAPH=1")
                add_test(NAME naive_n05_kvmem_prefix_${NAIVE_SPARSE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 4 kvmem_prefix ${NAIVE_SPARSE_KV_TYPE} fp8 layer_shard)
                set_tests_properties(naive_n05_kvmem_prefix_${NAIVE_SPARSE_KV_TYPE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
            endforeach()
            foreach(NAIVE_FP4_INDEXER_STORAGE layer_shard context_shard)
                add_test(NAME naive_n05_kvmem_fp4_${NAIVE_FP4_INDEXER_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 kvmem_fp4 ${NAIVE_FP4_INDEXER_STORAGE})
                set_tests_properties(naive_n05_kvmem_fp4_${NAIVE_FP4_INDEXER_STORAGE} PROPERTIES
                    LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "FP4 EXECUTION PASS")
                add_test(NAME naive_n05_kvmem_transition_fp4_${NAIVE_FP4_INDEXER_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 serving_kvmem_transition fp4 ${NAIVE_FP4_INDEXER_STORAGE} fp8)
                set_tests_properties(naive_n05_kvmem_transition_fp4_${NAIVE_FP4_INDEXER_STORAGE} PROPERTIES
                    LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "SERVING PAGE GROWTH PASS" ENVIRONMENT "FASTLLM_CUDA_GRAPH=1")
                add_test(NAME naive_n05_kvmem_prefix_fp4_${NAIVE_FP4_INDEXER_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 kvmem_prefix fp4 fp8 ${NAIVE_FP4_INDEXER_STORAGE})
                set_tests_properties(naive_n05_kvmem_prefix_fp4_${NAIVE_FP4_INDEXER_STORAGE} PROPERTIES
                    LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
            endforeach()
            foreach(NAIVE_GPU_FP4_STORAGE replicated layer_shard context_shard)
                add_test(NAME naive_n05_gpu_fp4_${NAIVE_GPU_FP4_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 gpu_fp4 ${NAIVE_GPU_FP4_STORAGE})
                add_test(NAME naive_n05_gpu_fp4_growth_${NAIVE_GPU_FP4_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 serving_page_growth fp4 ${NAIVE_GPU_FP4_STORAGE} fp8)
                add_test(NAME naive_n05_gpu_fp4_prefix_${NAIVE_GPU_FP4_STORAGE}
                    COMMAND naive_n05_verify_graph_test 4 history_serving fp4 fp8 ${NAIVE_GPU_FP4_STORAGE})
                set_tests_properties(naive_n05_gpu_fp4_${NAIVE_GPU_FP4_STORAGE}
                    naive_n05_gpu_fp4_growth_${NAIVE_GPU_FP4_STORAGE}
                    naive_n05_gpu_fp4_prefix_${NAIVE_GPU_FP4_STORAGE} PROPERTIES
                    LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    ENVIRONMENT "FASTLLM_CUDA_GRAPH=1")
            endforeach()
            add_test(NAME naive_n05_gpu_fp4_auto_indexer
                COMMAND naive_n05_verify_graph_test 4 gpu_fp4 replicated auto)
            set_tests_properties(naive_n05_gpu_fp4_auto_indexer PROPERTIES
                LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "FP4 EXECUTION PASS")
            foreach(NAIVE_PD_KV bf16 fp8 fp4)
                foreach(NAIVE_PD_STORAGE replicated layer_shard)
                    add_test(NAME naive_n05_pd_${NAIVE_PD_KV}_${NAIVE_PD_STORAGE}
                        COMMAND naive_n05_verify_graph_test 4 pd_state ${NAIVE_PD_KV} ${NAIVE_PD_STORAGE})
                    add_test(NAME naive_n05_pd_kvmem_${NAIVE_PD_KV}_${NAIVE_PD_STORAGE}
                        COMMAND naive_n05_verify_graph_test 4 pd_kvmem ${NAIVE_PD_KV} ${NAIVE_PD_STORAGE})
                    set_tests_properties(naive_n05_pd_kvmem_${NAIVE_PD_KV}_${NAIVE_PD_STORAGE} PROPERTIES
                        LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                        PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
                    set_tests_properties(naive_n05_pd_${NAIVE_PD_KV}_${NAIVE_PD_STORAGE} PROPERTIES
                        LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
                        PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
                endforeach()
            endforeach()
            add_test(NAME naive_n05_pd_draft_owner_commit COMMAND naive_n05_verify_graph_test 2 pd_owner_commit)
            set_tests_properties(naive_n05_pd_draft_owner_commit PROPERTIES LABELS "cuda;multigpu"
                ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "NAIVE PD OWNER COMMIT PASS")
            add_test(NAME naive_n05_pd_draft_dp COMMAND naive_n05_verify_graph_test 2 pd_draft fp8 replicated tcp 2)
            add_test(NAME naive_n05_pd_state_dp_fp4 COMMAND naive_n05_verify_graph_test 2 pd_state fp4 replicated tcp 2)
            add_test(NAME naive_n05_pd_draft_dp_fp4 COMMAND naive_n05_verify_graph_test 2 pd_draft fp4 replicated tcp 2)
            add_test(NAME naive_n05_pd_draft_tp_to_dp COMMAND naive_n05_verify_graph_test 4 pd_draft_tp_to_dp 2)
            set_tests_properties(naive_n05_pd_draft_dp naive_n05_pd_state_dp_fp4 naive_n05_pd_draft_dp_fp4
                naive_n05_pd_draft_tp_to_dp PROPERTIES
                LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
            foreach(NAIVE_PD_DRAFT_TP 1 2 4 mlp:4)
                foreach(NAIVE_PD_DRAFT_KV bf16 fp8)
                    string(REPLACE ":" "_" NAIVE_PD_DRAFT_NAME ${NAIVE_PD_DRAFT_TP})
                    add_test(NAME naive_n05_pd_draft_${NAIVE_PD_DRAFT_NAME}_${NAIVE_PD_DRAFT_KV}
                        COMMAND naive_n05_verify_graph_test 4 pd_draft ${NAIVE_PD_DRAFT_KV} layer_shard)
                    set_tests_properties(naive_n05_pd_draft_${NAIVE_PD_DRAFT_NAME}_${NAIVE_PD_DRAFT_KV} PROPERTIES
                        LABELS "cuda;multigpu" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                        ENVIRONMENT "FASTLLM_DSPARK_TP=${NAIVE_PD_DRAFT_TP}"
                        PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
                endforeach()
            endforeach()
            foreach(NAIVE_SPARSE_DRAFT_KV bf16 fp8)
                add_test(NAME naive_n05_kvmem_draft_${NAIVE_SPARSE_DRAFT_KV}
                    COMMAND naive_n05_verify_graph_test 2 kvmem_draft ${NAIVE_SPARSE_DRAFT_KV} 5 16384)
                add_test(NAME naive_n05_kvmem_draft_prefix_${NAIVE_SPARSE_DRAFT_KV}
                    COMMAND naive_n05_verify_graph_test 4 kvmem_draft_prefix ${NAIVE_SPARSE_DRAFT_KV})
                set_tests_properties(naive_n05_kvmem_draft_${NAIVE_SPARSE_DRAFT_KV}
                    naive_n05_kvmem_draft_prefix_${NAIVE_SPARSE_DRAFT_KV}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
                set_tests_properties(naive_n05_kvmem_draft_${NAIVE_SPARSE_DRAFT_KV}
                    PROPERTIES PASS_REGULAR_EXPRESSION "KVMEM DSPARK PASS")
                set_tests_properties(naive_n05_kvmem_draft_prefix_${NAIVE_SPARSE_DRAFT_KV}
                    PROPERTIES PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
            endforeach()
            foreach(NAIVE_PREFILL_KV bf16 fp8)
                add_test(NAME naive_n05_draft_prefill_batch_${NAIVE_PREFILL_KV}
                    COMMAND naive_n05_verify_graph_test 4 draft_prefill_batch ${NAIVE_PREFILL_KV})
                set_tests_properties(naive_n05_draft_prefill_batch_${NAIVE_PREFILL_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                    ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1"
                    PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
            endforeach()
            add_test(NAME naive_n05_kvmem_draft_small_cache COMMAND naive_n05_verify_graph_test 2 kvmem_draft fp8 5 2048)
            add_test(NAME naive_n05_kvmem_draft_block3 COMMAND naive_n05_verify_graph_test 2 kvmem_draft bf16 3 16384)
            add_test(NAME naive_n05_kvmem_draft_block7 COMMAND naive_n05_verify_graph_test 4 kvmem_draft fp8 7 4096)
            add_test(NAME naive_n05_kvmem_draft_tp8 COMMAND naive_n05_verify_graph_test 8 kvmem_draft fp8 5 16384)
            add_test(NAME naive_n05_kvmem_draft_warmup COMMAND naive_n05_verify_graph_test 2 kvmem_draft fp8 5 16384)
            add_test(NAME naive_n05_kvmem_draft_replicated COMMAND naive_n05_verify_graph_test 2 kvmem_draft fp8 5 16384 replicated)
            add_test(NAME naive_n05_kvmem_draft_scaled_indexer COMMAND naive_n05_verify_graph_test 2 kvmem_draft fp8 5 16384 scaled_fp8)
            add_test(NAME naive_n05_kvmem_draft_context_shard COMMAND naive_n05_verify_graph_test 4 kvmem_draft fp8 5 16384 context_shard)
            set_tests_properties(naive_n05_kvmem_draft_small_cache naive_n05_kvmem_draft_block3
                naive_n05_kvmem_draft_block7 naive_n05_kvmem_draft_tp8 naive_n05_kvmem_draft_warmup
                naive_n05_kvmem_draft_replicated naive_n05_kvmem_draft_scaled_indexer naive_n05_kvmem_draft_context_shard
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                PASS_REGULAR_EXPRESSION "KVMEM DSPARK PASS")
            set_tests_properties(naive_n05_kvmem_draft_warmup PROPERTIES ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1")
            foreach(NAIVE_CONTEXT_DRAFT_RANKS 2 4 8)
                foreach(NAIVE_CONTEXT_DRAFT_BLOCK 3 5 7)
                    add_test(NAME naive_n05_context_verify_${NAIVE_CONTEXT_DRAFT_RANKS}_${NAIVE_CONTEXT_DRAFT_BLOCK}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_CONTEXT_DRAFT_RANKS} kvmem_draft fp8
                            ${NAIVE_CONTEXT_DRAFT_BLOCK} 8192 context_shard)
                    set_tests_properties(naive_n05_context_verify_${NAIVE_CONTEXT_DRAFT_RANKS}_${NAIVE_CONTEXT_DRAFT_BLOCK}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                        PASS_REGULAR_EXPRESSION "KVMEM DSPARK PASS")
                endforeach()
            endforeach()
            foreach(NAIVE_GPU_CONTEXT_RANKS 2 4 8)
                foreach(NAIVE_GPU_CONTEXT_BLOCK 3 5 7)
                    add_test(NAME naive_n05_gpu_context_verify_${NAIVE_GPU_CONTEXT_RANKS}_${NAIVE_GPU_CONTEXT_BLOCK}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_GPU_CONTEXT_RANKS} gpu_context_draft fp8
                            ${NAIVE_GPU_CONTEXT_BLOCK} 8192 context_shard)
                    set_tests_properties(naive_n05_gpu_context_verify_${NAIVE_GPU_CONTEXT_RANKS}_${NAIVE_GPU_CONTEXT_BLOCK}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                        PASS_REGULAR_EXPRESSION "GPU CONTEXT DSPARK PASS")
                endforeach()
            endforeach()
            foreach(NAIVE_GPU_CONTEXT_KV bf16 fp8)
                add_test(NAME naive_n05_gpu_context_decode_${NAIVE_GPU_CONTEXT_KV}
                    COMMAND naive_n05_verify_graph_test 4 gpu_context ${NAIVE_GPU_CONTEXT_KV} fp8)
                set_tests_properties(naive_n05_gpu_context_decode_${NAIVE_GPU_CONTEXT_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    PASS_REGULAR_EXPRESSION "GPU CONTEXT MODEL PASS")
                add_test(NAME naive_n05_gpu_context_prefix_${NAIVE_GPU_CONTEXT_KV}
                    COMMAND naive_n05_verify_graph_test 4 draft_prefill_batch ${NAIVE_GPU_CONTEXT_KV} gpu_context)
                set_tests_properties(naive_n05_gpu_context_prefix_${NAIVE_GPU_CONTEXT_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                    ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1" PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
            endforeach()
            foreach(NAIVE_GPU_CONTEXT_MODE warmup failbegin failinstantiate)
                add_test(NAME naive_n05_gpu_context_verify_${NAIVE_GPU_CONTEXT_MODE}
                    COMMAND naive_n05_verify_graph_test 2 gpu_context_draft fp8 3 8192 context_shard ${NAIVE_GPU_CONTEXT_MODE})
                set_tests_properties(naive_n05_gpu_context_verify_${NAIVE_GPU_CONTEXT_MODE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1" PASS_REGULAR_EXPRESSION "GPU CONTEXT DSPARK PASS")
            endforeach()
            add_test(NAME naive_n05_context_verify_warmup
                COMMAND naive_n05_verify_graph_test 4 kvmem_draft fp8 3 8192 context_shard warmup)
            set_tests_properties(naive_n05_context_verify_warmup PROPERTIES
                ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1" LABELS "cuda;multigpu"
                SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300 PASS_REGULAR_EXPRESSION "KVMEM DSPARK PASS")
            foreach(NAIVE_CONTEXT_DRAFT_FAILURE failbegin failinstantiate)
                add_test(NAME naive_n05_context_verify_${NAIVE_CONTEXT_DRAFT_FAILURE}
                    COMMAND naive_n05_verify_graph_test 2 kvmem_draft fp8 3 8192 context_shard ${NAIVE_CONTEXT_DRAFT_FAILURE})
                set_tests_properties(naive_n05_context_verify_${NAIVE_CONTEXT_DRAFT_FAILURE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    PASS_REGULAR_EXPRESSION "KVMEM DSPARK PASS")
            endforeach()
            add_test(NAME naive_n05_serving_large COMMAND naive_n05_verify_graph_test 4 serving_large)
            set_tests_properties(naive_n05_serving_large
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            add_test(NAME naive_n05_kvmem_pool COMMAND naive_n05_verify_graph_test 4 kvmem_pool fp8)
            foreach(NAIVE_GPU_POOL_KV bf16 fp8)
                add_test(NAME naive_n05_gpu_shared_pool_${NAIVE_GPU_POOL_KV}
                    COMMAND naive_n05_verify_graph_test 4 gpu_pool ${NAIVE_GPU_POOL_KV} context_shard)
                set_tests_properties(naive_n05_gpu_shared_pool_${NAIVE_GPU_POOL_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                    PASS_REGULAR_EXPRESSION "GPU POOL PASS")
            endforeach()
            add_test(NAME naive_n05_gpu_shared_pool_single_prefill
                COMMAND naive_n05_verify_graph_test 4 gpu_pool fp8 context_shard single_prefill)
            add_test(NAME naive_n05_gpu_shared_pool_layer_shard
                COMMAND naive_n05_verify_graph_test 4 gpu_pool fp8 layer_shard)
            set_tests_properties(naive_n05_gpu_shared_pool_single_prefill naive_n05_gpu_shared_pool_layer_shard
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                PASS_REGULAR_EXPRESSION "GPU POOL PASS")
            set_tests_properties(naive_n05_kvmem_pool
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                PASS_REGULAR_EXPRESSION "KVMEM POOL PASS")
            add_test(NAME naive_n05_kvmem_fp8_scaled COMMAND naive_n05_verify_graph_test 4 kvmem fp8 fp8)
            set_tests_properties(naive_n05_kvmem_fp8_scaled
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "KVMEM MODEL PASS")
            add_test(NAME naive_n05_kv_pool COMMAND naive_n05_verify_graph_test 2 kv_pool)
            set_tests_properties(naive_n05_kv_pool PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "KV POOL PASS")
            add_test(NAME naive_n05_draft_moe COMMAND naive_n05_verify_graph_test 1 draft_moe)
            set_tests_properties(naive_n05_draft_moe PROPERTIES
                ENVIRONMENT "FASTLLM_DSPARK_TP=1" LABELS "cuda" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "DRAFT MOE PASS")
            add_test(NAME naive_n05_draft_prefill_tail COMMAND naive_n05_verify_graph_test 1 draft_prefill_tail)
            set_tests_properties(naive_n05_draft_prefill_tail PROPERTIES
                LABELS "cuda" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "DRAFT PREFILL TAIL PASS")
            foreach(NAIVE_KV_TYPE bf16 fp8)
                add_test(NAME naive_n05_draft_prefix_${NAIVE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 4 draft_prefix ${NAIVE_KV_TYPE})
                set_tests_properties(naive_n05_draft_prefix_${NAIVE_KV_TYPE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
                add_test(NAME naive_n05_kv_pool_churn_${NAIVE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 2 kv_pool_churn ${NAIVE_KV_TYPE})
                set_tests_properties(naive_n05_kv_pool_churn_${NAIVE_KV_TYPE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "KV CHURN PASS")
                add_test(NAME naive_n05_serving_page_growth_${NAIVE_KV_TYPE}
                    COMMAND naive_n05_verify_graph_test 2 serving_page_growth ${NAIVE_KV_TYPE})
                set_tests_properties(naive_n05_serving_page_growth_${NAIVE_KV_TYPE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "SERVING PAGE GROWTH PASS")
            endforeach()
            foreach(NAIVE_RING_INITIAL_MODE eager graph)
                add_test(NAME naive_n05_swa_ring_toggle_${NAIVE_RING_INITIAL_MODE}
                    COMMAND naive_n05_verify_graph_test 8 swa_ring_toggle ${NAIVE_RING_INITIAL_MODE})
                set_tests_properties(naive_n05_swa_ring_toggle_${NAIVE_RING_INITIAL_MODE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "SWA RING TOGGLE PASS")
            endforeach()
            foreach(NAIVE_BATCH_KV bf16 fp8)
                add_test(NAME naive_n05_verify_batch_${NAIVE_BATCH_KV}
                    COMMAND naive_n05_verify_graph_test 8 verify_batch ${NAIVE_BATCH_KV})
                set_tests_properties(naive_n05_verify_batch_${NAIVE_BATCH_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "VERIFY BATCH PASS")
                add_test(NAME naive_n05_verify_batch_layer_shard_${NAIVE_BATCH_KV}
                    COMMAND naive_n05_verify_graph_test 4 verify_batch ${NAIVE_BATCH_KV} normal layer_shard)
                set_tests_properties(naive_n05_verify_batch_layer_shard_${NAIVE_BATCH_KV} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "VERIFY BATCH PASS")
            endforeach()
            foreach(NAIVE_BATCH_DRAFT split merged)
                add_test(NAME naive_n05_draft_batch_${NAIVE_BATCH_DRAFT}
                    COMMAND naive_n05_verify_graph_test 1 draft_batch ${NAIVE_BATCH_DRAFT})
                set_tests_properties(naive_n05_draft_batch_${NAIVE_BATCH_DRAFT} PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120
                    PASS_REGULAR_EXPRESSION "DRAFT BATCH PASS")
            endforeach()
            foreach(NAIVE_BATCH_FAILURE failbegin failinstantiate)
                add_test(NAME naive_n05_draft_batch_${NAIVE_BATCH_FAILURE}
                    COMMAND naive_n05_verify_graph_test 1 draft_batch merged 7 ${NAIVE_BATCH_FAILURE})
                set_tests_properties(naive_n05_draft_batch_${NAIVE_BATCH_FAILURE} PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
                add_test(NAME naive_n05_verify_batch_${NAIVE_BATCH_FAILURE}
                    COMMAND naive_n05_verify_graph_test 8 verify_batch fp8 ${NAIVE_BATCH_FAILURE})
                set_tests_properties(naive_n05_verify_batch_${NAIVE_BATCH_FAILURE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            endforeach()
            foreach(NAIVE_DRAFT_BLOCK 2 5 8 15)
                add_test(NAME naive_n05_draft_batch_block${NAIVE_DRAFT_BLOCK}
                    COMMAND naive_n05_verify_graph_test 1 draft_batch merged ${NAIVE_DRAFT_BLOCK})
                set_tests_properties(naive_n05_draft_batch_block${NAIVE_DRAFT_BLOCK} PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            endforeach()
            foreach(NAIVE_DRAFT_TP_BLOCK 3 5 7)
                add_test(NAME naive_n05_draft_tp_batch_block${NAIVE_DRAFT_TP_BLOCK}
                    COMMAND naive_n05_verify_graph_test 2 draft_batch merged ${NAIVE_DRAFT_TP_BLOCK})
                set_tests_properties(naive_n05_draft_tp_batch_block${NAIVE_DRAFT_TP_BLOCK} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            endforeach()
            foreach(NAIVE_DRAFT_PREFIX_KV bf16 fp8)
                add_test(NAME naive_n05_draft_tp_prefix_${NAIVE_DRAFT_PREFIX_KV}
                    COMMAND naive_n05_verify_graph_test 4 draft_prefix ${NAIVE_DRAFT_PREFIX_KV})
                set_tests_properties(naive_n05_draft_tp_prefix_${NAIVE_DRAFT_PREFIX_KV} PROPERTIES
                    ENVIRONMENT "FASTLLM_DSPARK_TP=4" LABELS "cuda;multigpu"
                    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                    PASS_REGULAR_EXPRESSION "DSPARK PREFIX PASS")
            endforeach()
            add_test(NAME naive_n05_draft_tp8_large COMMAND naive_n05_verify_graph_test 8 draft_tp_large)
            add_test(NAME naive_n05_draft_tp8_wide COMMAND naive_n05_verify_graph_test 8 draft_tp_wide)
            set_tests_properties(naive_n05_draft_tp8_wide PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            set_tests_properties(naive_n05_draft_tp8_large PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            add_test(NAME naive_n05_draft_tp8_batch COMMAND naive_n05_verify_graph_test 8 draft_batch merged 5)
            set_tests_properties(naive_n05_draft_tp8_batch PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            foreach(NAIVE_DRAFT_TP_FAILURE failbegin failinstantiate)
                add_test(NAME naive_n05_draft_tp_batch_${NAIVE_DRAFT_TP_FAILURE}
                    COMMAND naive_n05_verify_graph_test 2 draft_batch merged 5 ${NAIVE_DRAFT_TP_FAILURE})
                set_tests_properties(naive_n05_draft_tp_batch_${NAIVE_DRAFT_TP_FAILURE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            endforeach()
            add_test(NAME naive_n05_draft_unbound_fallback
                COMMAND naive_n05_verify_graph_test 2 draft_batch merged 5 unbound)
            set_tests_properties(naive_n05_draft_unbound_fallback PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            foreach(NAIVE_SPECULATIVE_MODE graph batch5 batch8 failbegin failinstantiate)
                add_test(NAME naive_n05_speculative_serving_${NAIVE_SPECULATIVE_MODE}
                    COMMAND naive_n05_verify_graph_test 2 speculative_serving ${NAIVE_SPECULATIVE_MODE})
                set_tests_properties(naive_n05_speculative_serving_${NAIVE_SPECULATIVE_MODE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE
                    PASS_REGULAR_EXPRESSION "SPECULATIVE SERVING PASS"
                    ENVIRONMENT "FASTLLM_CUDA_SERVING_WARMUP=1;FASTLLM_DSPARK_TP=1")
            endforeach()
            add_test(NAME naive_n05_verify_selection_graph COMMAND naive_n05_verify_graph_test 8 selection)
            set_tests_properties(naive_n05_verify_selection_graph
                PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "VERIFY SELECTION PASS")
            foreach(NAIVE_VERIFY_MODE eager graph failbegin failinstantiate)
                add_test(NAME naive_n05_verify_${NAIVE_VERIFY_MODE}
                    COMMAND naive_n05_verify_graph_test 8 verify_graph ${NAIVE_VERIFY_MODE})
                set_tests_properties(naive_n05_verify_${NAIVE_VERIFY_MODE}
                    PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "VERIFY GRAPH PASS")
                foreach(NAIVE_RING_TYPE bf16 fp8)
                    add_test(NAME naive_n05_verify_ring_${NAIVE_RING_TYPE}_${NAIVE_VERIFY_MODE}
                        COMMAND naive_n05_verify_graph_test 8 verify_graph ${NAIVE_VERIFY_MODE} ${NAIVE_RING_TYPE} ring)
                    set_tests_properties(naive_n05_verify_ring_${NAIVE_RING_TYPE}_${NAIVE_VERIFY_MODE}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "VERIFY GRAPH PASS")
                endforeach()
                add_test(NAME naive_n05_verify_fp8_kv_${NAIVE_VERIFY_MODE}
                    COMMAND naive_n05_verify_graph_test 8 verify_graph ${NAIVE_VERIFY_MODE} fp8)
                set_tests_properties(naive_n05_verify_fp8_kv_${NAIVE_VERIFY_MODE}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "VERIFY GRAPH PASS")
            endforeach()
            foreach(NAIVE_HISTORY_RANKS 2 4 8)
                add_test(NAME naive_n05_tp_features_${NAIVE_HISTORY_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_HISTORY_RANKS} feature_graph)
                set_tests_properties(naive_n05_tp_features_${NAIVE_HISTORY_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "FEATURE GRAPH PASS")
                foreach(NAIVE_HISTORY_MODE eager graph)
                    add_test(NAME naive_n05_tp_history_${NAIVE_HISTORY_RANKS}_${NAIVE_HISTORY_MODE}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_HISTORY_RANKS} history ${NAIVE_HISTORY_MODE})
                    set_tests_properties(naive_n05_tp_history_${NAIVE_HISTORY_RANKS}_${NAIVE_HISTORY_MODE}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
                endforeach()
            endforeach()
            foreach(NAIVE_BATCH_RANKS 2 8)
                foreach(NAIVE_BATCH_MODE eager graph)
                    add_test(NAME naive_n05_batch_${NAIVE_BATCH_RANKS}_${NAIVE_BATCH_MODE}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_BATCH_RANKS} batch ${NAIVE_BATCH_MODE})
                    set_tests_properties(naive_n05_batch_${NAIVE_BATCH_RANKS}_${NAIVE_BATCH_MODE}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "BATCH PASS")
                endforeach()
                add_test(NAME naive_n05_batch_prefill_${NAIVE_BATCH_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_BATCH_RANKS} batch_prefill)
                set_tests_properties(naive_n05_batch_prefill_${NAIVE_BATCH_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "PACKED PREFILL PASS")
                add_test(NAME naive_n05_batch_prefill_long_${NAIVE_BATCH_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_BATCH_RANKS} batch_prefill_long)
                set_tests_properties(naive_n05_batch_prefill_long_${NAIVE_BATCH_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "PACKED PREFILL PASS")
            endforeach()
            foreach(NAIVE_SERVING_RANKS 2 8)
                foreach(NAIVE_INDEXER_KV bf16 fp8)
                    add_test(NAME naive_n05_indexer_storage_${NAIVE_SERVING_RANKS}_${NAIVE_INDEXER_KV}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} indexer_storage ${NAIVE_INDEXER_KV} fp8)
                    set_tests_properties(naive_n05_indexer_storage_${NAIVE_SERVING_RANKS}_${NAIVE_INDEXER_KV}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        ENVIRONMENT "FASTLLM_CUDA_CUSTOM_ALLREDUCE=1"
                        PASS_REGULAR_EXPRESSION "INDEXER STORAGE PASS")
                endforeach()
                add_test(NAME naive_n05_indexer_storage_history_${NAIVE_SERVING_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} history_serving fp8 fp8 layer_shard)
                set_tests_properties(naive_n05_indexer_storage_history_${NAIVE_SERVING_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
                foreach(NAIVE_WORKSPACE_DTYPE bf16 fp8)
                    add_test(NAME naive_n05_swa_workspace_${NAIVE_SERVING_RANKS}_${NAIVE_WORKSPACE_DTYPE}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} swa_workspace ${NAIVE_WORKSPACE_DTYPE})
                    set_tests_properties(naive_n05_swa_workspace_${NAIVE_SERVING_RANKS}_${NAIVE_WORKSPACE_DTYPE}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "SWA WORKSPACE PASS")
                endforeach()
                add_test(NAME naive_n05_history_serving_${NAIVE_SERVING_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} history_serving)
                set_tests_properties(naive_n05_history_serving_${NAIVE_SERVING_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
                add_test(NAME naive_n05_history_serving_fp8_${NAIVE_SERVING_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} history_serving fp8)
                set_tests_properties(naive_n05_history_serving_fp8_${NAIVE_SERVING_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "TP GPU PREFIX PASS")
                add_test(NAME naive_n05_serving_graph_${NAIVE_SERVING_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} serving_graph)
                set_tests_properties(naive_n05_serving_graph_${NAIVE_SERVING_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
                add_test(NAME naive_n05_serving_ragged_${NAIVE_SERVING_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_SERVING_RANKS} serving_ragged)
                set_tests_properties(naive_n05_serving_ragged_${NAIVE_SERVING_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            endforeach()
            foreach(NAIVE_PIPELINE_MODE serving_pipeline serving_pipeline_fallback serving_pipeline_nopeer)
                add_test(NAME naive_n05_${NAIVE_PIPELINE_MODE} COMMAND naive_n05_verify_graph_test 2 ${NAIVE_PIPELINE_MODE})
                set_tests_properties(naive_n05_${NAIVE_PIPELINE_MODE} PROPERTIES
                    LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            endforeach()
            add_test(NAME naive_n05_serving_selection_fallback
                COMMAND naive_n05_verify_graph_test 2 serving_graph failselection)
            set_tests_properties(naive_n05_serving_selection_fallback PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            add_test(NAME naive_n05_serving_invalidation
                COMMAND naive_n05_verify_graph_test 2 serving_invalidation)
            add_test(NAME naive_n05_swa_dp_heads COMMAND naive_n05_swa_verify_test dp_heads)
            set_tests_properties(naive_n05_swa_dp_heads PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77)
            foreach(NAIVE_PD_GROUPS 2 4 8)
                add_test(NAME naive_n05_pd_group_${NAIVE_PD_GROUPS}
                    COMMAND naive_n05_verify_graph_test 8 pd_group ${NAIVE_PD_GROUPS})
                set_tests_properties(naive_n05_pd_group_${NAIVE_PD_GROUPS}
                    PROPERTIES LABELS "cuda;naive;pd" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
            endforeach()
            add_test(NAME naive_n05_pd_group_draft COMMAND naive_n05_verify_graph_test 2 pd_group_draft)
            set_tests_properties(naive_n05_pd_group_draft PROPERTIES LABELS "cuda;naive;pd" RUN_SERIAL TRUE
                TIMEOUT 300 SKIP_RETURN_CODE 77 PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
            add_test(NAME naive_n05_pd_group_4_to_8 COMMAND naive_n05_verify_graph_test 4 pd_group 4 fp8 8)
            add_test(NAME naive_n05_pd_group_8_to_4 COMMAND naive_n05_verify_graph_test 8 pd_group 8 fp8 4)
            set_tests_properties(naive_n05_pd_group_4_to_8 naive_n05_pd_group_8_to_4
                PROPERTIES LABELS "cuda;naive;pd" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "NAIVE PD STATE PASS")
            foreach(NAIVE_DP_GROUPS 2 4 8)
                add_test(NAME naive_n05_attention_dp_sampling_${NAIVE_DP_GROUPS}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_sampling ${NAIVE_DP_GROUPS})
                set_tests_properties(naive_n05_attention_dp_sampling_${NAIVE_DP_GROUPS}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "CUDA SAMPLING PASS")
                add_test(NAME naive_n05_attention_dp_serving_${NAIVE_DP_GROUPS}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_serving ${NAIVE_DP_GROUPS})
                set_tests_properties(naive_n05_attention_dp_serving_${NAIVE_DP_GROUPS}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP SERVING PLAN PASS")
                add_test(NAME naive_n05_attention_dp_pipeline_${NAIVE_DP_GROUPS}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_pipeline ${NAIVE_DP_GROUPS})
                set_tests_properties(naive_n05_attention_dp_pipeline_${NAIVE_DP_GROUPS}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP PIPELINE PASS")
                foreach(NAIVE_DP_KV bf16 fp8)
                    add_test(NAME naive_n05_attention_dp_pipeline_history_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        COMMAND naive_n05_verify_graph_test 8 attention_dp_pipeline ${NAIVE_DP_GROUPS} ${NAIVE_DP_KV} history)
                    set_tests_properties(naive_n05_attention_dp_pipeline_history_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                        PASS_REGULAR_EXPRESSION "ATTENTION DP PIPELINE PASS")
                    add_test(NAME naive_n05_attention_dp_pipeline_grammar_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        COMMAND naive_n05_verify_graph_test 8 attention_dp_pipeline ${NAIVE_DP_GROUPS} ${NAIVE_DP_KV} history grammar)
                    set_tests_properties(naive_n05_attention_dp_pipeline_grammar_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                        PASS_REGULAR_EXPRESSION "ATTENTION DP PIPELINE PASS")
                    add_test(NAME naive_n05_attention_dp_ring_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        COMMAND naive_n05_verify_graph_test 8 attention_dp_ring ${NAIVE_DP_GROUPS} ${NAIVE_DP_KV})
                    set_tests_properties(naive_n05_attention_dp_ring_${NAIVE_DP_GROUPS}_${NAIVE_DP_KV}
                        PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77)
                endforeach()
            endforeach()
            add_test(NAME naive_n05_attention_dp_pipeline_8_bf16
                COMMAND naive_n05_verify_graph_test 8 attention_dp_pipeline 8 bf16)
            foreach(NAIVE_DP_BOUNDARY 248 2038)
                add_test(NAME naive_n05_attention_dp_pipeline_boundary_${NAIVE_DP_BOUNDARY}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_pipeline 8 fp8 history grammar ${NAIVE_DP_BOUNDARY})
                set_tests_properties(naive_n05_attention_dp_pipeline_boundary_${NAIVE_DP_BOUNDARY}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                    PASS_REGULAR_EXPRESSION "ATTENTION DP PIPELINE PASS")
            endforeach()
            set_tests_properties(naive_n05_attention_dp_pipeline_8_bf16
                PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "ATTENTION DP PIPELINE PASS")
            add_test(NAME naive_n05_attention_dp_serving_1024
                COMMAND naive_n05_verify_graph_test 8 attention_dp_serving_large 8)
            set_tests_properties(naive_n05_attention_dp_serving_1024
                PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 600 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "ATTENTION DP SERVING PASS.*requests=1024")
            add_test(NAME naive_n05_attention_dp_serving_fallback
                COMMAND naive_n05_verify_graph_test 8 attention_dp_serving 8 failinstantiate)
            set_tests_properties(naive_n05_attention_dp_serving_fallback
                PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77
                PASS_REGULAR_EXPRESSION "ATTENTION DP SERVING PASS")
            foreach(NAIVE_DP_CASE kvmem failbegin failinstantiate)
                add_test(NAME naive_n05_attention_dp_ring_${NAIVE_DP_CASE}
                    COMMAND naive_n05_verify_graph_test 8 attention_dp_ring 8 fp8 ${NAIVE_DP_CASE})
                set_tests_properties(naive_n05_attention_dp_ring_${NAIVE_DP_CASE}
                    PROPERTIES LABELS "cuda;naive" RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77)
            endforeach()
            add_test(NAME naive_n05_serving_padding COMMAND naive_n05_verify_graph_test 8 serving_padding)
            set_tests_properties(naive_n05_serving_padding PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            set_tests_properties(naive_n05_serving_invalidation
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "SERVING INVALIDATION PASS")
            add_test(NAME naive_n05_serving_graph_fallback
                COMMAND naive_n05_verify_graph_test 2 serving_graph failinstantiate)
            set_tests_properties(naive_n05_serving_graph_fallback
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "SERVING GRAPH PASS")
            add_test(NAME naive_n05_batch_separate_qkv COMMAND naive_n05_verify_graph_test 8 batch graph separate)
            set_tests_properties(naive_n05_batch_separate_qkv
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "BATCH PASS")
            foreach(NAIVE_DRAFT_MODE graph failbegin failinstantiate)
                add_test(NAME naive_n05_draft_${NAIVE_DRAFT_MODE}
                    COMMAND naive_n05_verify_graph_test 1 draft_graph ${NAIVE_DRAFT_MODE})
                set_tests_properties(naive_n05_draft_${NAIVE_DRAFT_MODE}
                    PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                    PASS_REGULAR_EXPRESSION "DRAFT GRAPH PASS")
            endforeach()
            add_test(NAME naive_n05_draft_dp_bindings_2
                COMMAND naive_n05_verify_graph_test 2 draft_dp_wide 65 large)
            set_tests_properties(naive_n05_draft_dp_bindings_2
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "DRAFT WIDE PASS")
            foreach(NAIVE_DRAFT_RANKS 2 4 8)
                add_test(NAME naive_n05_draft_dp_sampling_${NAIVE_DRAFT_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_DRAFT_RANKS} attention_dp_dspark ${NAIVE_DRAFT_RANKS} 3 sample graph)
                set_tests_properties(naive_n05_draft_dp_sampling_${NAIVE_DRAFT_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    ENVIRONMENT "FASTLLM_DSPARK_TP=dp:${NAIVE_DRAFT_RANKS}"
                    PASS_REGULAR_EXPRESSION "ATTENTION DP DSPARK PASS")
                add_test(NAME naive_n05_draft_dp_${NAIVE_DRAFT_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_DRAFT_RANKS} draft_dp)
                set_tests_properties(naive_n05_draft_dp_${NAIVE_DRAFT_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "DRAFT DP[0-9]+ PASS")
                add_test(NAME naive_n05_draft_dp_storage_${NAIVE_DRAFT_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_DRAFT_RANKS} draft_dp_storage)
                set_tests_properties(naive_n05_draft_dp_storage_${NAIVE_DRAFT_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "DRAFT DP STORAGE PASS")
                add_test(NAME naive_n05_draft_context_tp_${NAIVE_DRAFT_RANKS}
                    COMMAND naive_n05_verify_graph_test ${NAIVE_DRAFT_RANKS} draft_context_tp)
                set_tests_properties(naive_n05_draft_context_tp_${NAIVE_DRAFT_RANKS}
                    PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                    PASS_REGULAR_EXPRESSION "DRAFT CONTEXT TP[0-9]+ PASS")
                foreach(NAIVE_DRAFT_STRATEGY draft_tp draft_tp_auto draft_mlp_tp draft_mlp_tp_mqa)
                    add_test(NAME naive_n05_${NAIVE_DRAFT_STRATEGY}_${NAIVE_DRAFT_RANKS}
                        COMMAND naive_n05_verify_graph_test ${NAIVE_DRAFT_RANKS} ${NAIVE_DRAFT_STRATEGY})
                    set_tests_properties(naive_n05_${NAIVE_DRAFT_STRATEGY}_${NAIVE_DRAFT_RANKS}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "DRAFT (MLP )?TP[0-9]+ PASS")
                endforeach()
            endforeach()
            add_test(NAME naive_n05_draft_dp_rejection_target_tp
                COMMAND naive_n05_verify_graph_test 2 attention_dp_dspark 1 3 sample graph)
            add_test(NAME naive_n05_draft_dp_rejection_eager
                COMMAND naive_n05_verify_graph_test 2 attention_dp_dspark 2 3 sample_oracle eager)
            add_test(NAME naive_n05_draft_dp_rejection_fail_begin
                COMMAND naive_n05_verify_graph_test 2 attention_dp_dspark 2 5 sample_oracle fail_begin)
            add_test(NAME naive_n05_draft_dp_rejection_fail_instantiate
                COMMAND naive_n05_verify_graph_test 2 attention_dp_dspark 2 7 sample_oracle fail_instantiate)
            add_test(NAME naive_n05_draft_dp_rejection_tools
                COMMAND naive_n05_verify_graph_test 2 attention_dp_dspark 2 5 sample_tools graph)
            set_tests_properties(naive_n05_draft_dp_rejection_target_tp naive_n05_draft_dp_rejection_eager
                naive_n05_draft_dp_rejection_fail_begin naive_n05_draft_dp_rejection_fail_instantiate
                naive_n05_draft_dp_rejection_tools
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                ENVIRONMENT "FASTLLM_DSPARK_TP=dp:2" PASS_REGULAR_EXPRESSION "ATTENTION DP DSPARK PASS")
            add_test(NAME naive_n05_draft_dp_verify_scatter
                COMMAND naive_n05_verify_graph_test 8 attention_dp_verify 8 fp8 scatter graph)
            set_tests_properties(naive_n05_draft_dp_verify_scatter
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "ATTENTION DP VERIFY PASS")
            foreach(NAIVE_DRAFT_STRATEGY draft_tp draft_mlp_tp)
                foreach(NAIVE_DRAFT_FAILURE failbegin failinstantiate)
                    add_test(NAME naive_n05_${NAIVE_DRAFT_STRATEGY}_${NAIVE_DRAFT_FAILURE}
                        COMMAND naive_n05_verify_graph_test 2 ${NAIVE_DRAFT_STRATEGY} ${NAIVE_DRAFT_FAILURE})
                    set_tests_properties(naive_n05_${NAIVE_DRAFT_STRATEGY}_${NAIVE_DRAFT_FAILURE}
                        PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "DRAFT (MLP )?TP2 PASS")
                endforeach()
            endforeach()
            add_test(NAME naive_n05_draft_mlp_tp_offset COMMAND naive_n05_verify_graph_test 2 draft_mlp_tp_offset)
            set_tests_properties(naive_n05_draft_mlp_tp_offset PROPERTIES
                LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                PASS_REGULAR_EXPRESSION "DRAFT MLP TP2 PASS")
            add_test(NAME naive_n05_tp_graph COMMAND "${CMAKE_COMMAND}"
                "-DTEST_EXECUTABLE=$<TARGET_FILE:naive_n05_tp_graph_test>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/naive-tp-graph"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/test/basic/run_naive_tp_graph_test.cmake")
            # Keep the reduction tree fixed across the separate eager/graph
            # processes: auto tuning can otherwise choose different backends.
            set_tests_properties(naive_n05_tp_graph PROPERTIES
                ENVIRONMENT "FASTLLM_CUDA_CUSTOM_ALLREDUCE=1" LABELS cuda RUN_SERIAL TRUE TIMEOUT 1450
                SKIP_REGULAR_EXPRESSION "FASTLLM_TEST_SKIP_NO_DEVICE")
            add_test(NAME naive_n05_tp_fp8_graph COMMAND "${CMAKE_COMMAND}"
                "-DTEST_EXECUTABLE=$<TARGET_FILE:naive_n05_tp_graph_test>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/naive-tp-fp8-graph"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/test/basic/run_naive_tp_graph_test.cmake")
            set_tests_properties(naive_n05_tp_fp8_graph PROPERTIES
                ENVIRONMENT "FASTLLM_TEST_NAIVE_FP8=1;FASTLLM_CUDA_CUSTOM_ALLREDUCE=1" LABELS "cuda;multigpu"
                RUN_SERIAL TRUE TIMEOUT 1450 SKIP_REGULAR_EXPRESSION "FASTLLM_TEST_SKIP_NO_DEVICE")
        endif()

        add_executable(naive_n05_tp_test test/basic/test_naive_n05_tp.cpp)
        target_link_libraries(naive_n05_tp_test PRIVATE fastllm)
        target_include_directories(naive_n05_tp_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_tp COMMAND naive_n05_tp_test)
        set_tests_properties(naive_n05_tp PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: packed CPU/GPU")

        add_executable(naive_n05_decode_test test/basic/test_naive_n05_decode.cpp)
        target_link_libraries(naive_n05_decode_test PRIVATE fastllm)
        target_include_directories(naive_n05_decode_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_decode COMMAND naive_n05_decode_test)
        set_tests_properties(naive_n05_decode PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(cuda_qwen4_paged_cache_test test/basic/test_cuda_qwen4_paged_cache.cpp)
        target_link_libraries(cuda_qwen4_paged_cache_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_paged_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_qwen4_paged_cache cuda_qwen4_paged_cache_test "ALL_PASS" 180)
        set_tests_properties(cuda_qwen4_paged_cache PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_qwen4_gdn_output_test test/basic/test_cuda_qwen4_gdn_output.cpp)
        target_link_libraries(cuda_qwen4_gdn_output_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_gdn_output_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_qwen4_gdn_output cuda_qwen4_gdn_output_test "ALL_PASS" 180)
        set_tests_properties(cuda_qwen4_gdn_output PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(naive_n05_decode_graph_test test/basic/test_naive_n05_decode_graph.cpp)
        target_link_libraries(naive_n05_decode_graph_test PRIVATE fastllm)
        target_include_directories(naive_n05_decode_graph_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if ("src/devices/cuda/models/naive-n05-indexer.cu" IN_LIST FASTLLM_CUDA_SM90_SOURCES)
            target_compile_definitions(naive_n05_decode_graph_test PRIVATE FASTLLM_ENABLE_NAIVE_INDEXER_SM90)
        endif()
        add_test(NAME naive_n05_router_batch COMMAND naive_n05_decode_graph_test --router-batch)
        set_tests_properties(naive_n05_router_batch PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "ROUTER BATCH PASS")
        if (TARGET fastllm_mxfp8_linear_sm103)
            add_test(NAME naive_n05_projection_pack COMMAND naive_n05_decode_graph_test --projection-pack)
            set_tests_properties(naive_n05_projection_pack PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()
        add_test(NAME naive_n05_decode_graph COMMAND naive_n05_decode_graph_test)
        set_tests_properties(naive_n05_decode_graph PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "DECODE GRAPH PASS")

        if (TARGET fastllm_naive_dsa_fused)
            add_executable(naive_n05_dsa_topk_test test/basic/test_naive_n05_dsa_topk.cu)
            target_link_libraries(naive_n05_dsa_topk_test PRIVATE fastllm)
            target_include_directories(naive_n05_dsa_topk_test BEFORE PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_dsa/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/devices/cuda/models"
                "${FASTLLM_CUTLASS_DIR}/include")
            set_target_properties(naive_n05_dsa_topk_test PROPERTIES
                CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            target_compile_options(naive_n05_dsa_topk_test PRIVATE
                "--generate-code=arch=compute_103a,code=sm_103a" "--expt-relaxed-constexpr"
                "--ftz=false" "--prec-div=true" "--prec-sqrt=true")
            add_test(NAME naive_n05_dsa_topk COMMAND naive_n05_dsa_topk_test)
            set_tests_properties(naive_n05_dsa_topk PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "DSA TOPK PASS")
            add_executable(naive_n05_dsa_layer_test test/basic/test_naive_n05_dsa_layer.cu)
            target_link_libraries(naive_n05_dsa_layer_test PRIVATE fastllm Threads::Threads)
            add_test(NAME naive_n05_dp_dsa_verify COMMAND naive_n05_dsa_layer_test dp)
            set_tests_properties(naive_n05_dp_dsa_verify PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
            set_target_properties(naive_n05_dsa_layer_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            if (TARGET fastllm_mxfp8_linear_sm103)
                add_test(NAME naive_n05_dsa_verify_fp8_kv COMMAND naive_n05_dsa_layer_test fp8-kv tp --mxfp8)
                set_tests_properties(naive_n05_dsa_verify_fp8_kv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            endif()
            foreach(format bf16 fp8)
                if (TARGET fastllm_mxfp8_linear_sm103)
                    add_test(NAME naive_n05_dsa_mxfp8_${format} COMMAND naive_n05_dsa_layer_test ${format} tp --mxfp8)
                    set_tests_properties(naive_n05_dsa_mxfp8_${format} PROPERTIES
                        LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
                endif()
                foreach(mode local mixed streams tp router)
                    add_test(NAME naive_n05_dsa_layer_${format}_${mode} COMMAND naive_n05_dsa_layer_test ${format} ${mode})
                    set_tests_properties(naive_n05_dsa_layer_${format}_${mode} PROPERTIES
                        LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240
                        PASS_REGULAR_EXPRESSION "DSA LAYER PASS")
                endforeach()
            endforeach()
            add_executable(naive_n05_dsa_fused_test test/basic/test_naive_n05_dsa_fused.cu)
            target_link_libraries(naive_n05_dsa_fused_test PRIVATE fastllm)
            target_include_directories(naive_n05_dsa_fused_test PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_dsa/include")
            set_target_properties(naive_n05_dsa_fused_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME naive_n05_dsa_fused_bf16 COMMAND naive_n05_dsa_fused_test bf16)
            add_test(NAME naive_n05_dsa_fused_fp8 COMMAND naive_n05_dsa_fused_test)
            set_tests_properties(naive_n05_dsa_fused_bf16 naive_n05_dsa_fused_fp8 PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
                PASS_REGULAR_EXPRESSION "FUSED DSA PASS")
        endif()

        if (FASTLLM_NAIVE_SM90_ENABLED AND FASTLLM_DEEPGEMM_FP8_SM90_ENABLED)
            add_executable(naive_n05_dp_dsa32_test test/basic/test_naive_n05_dp_dsa32.cu)
            target_link_libraries(naive_n05_dp_dsa32_test PRIVATE fastllm)
            set_target_properties(naive_n05_dp_dsa32_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME naive_n05_dp_dsa32 COMMAND naive_n05_dp_dsa32_test)
            set_tests_properties(naive_n05_dp_dsa32 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()

        add_executable(naive_n05_dsa_batch_test test/basic/test_naive_n05_dsa_batch.cpp)
        target_link_libraries(naive_n05_dsa_batch_test PRIVATE fastllm)
        target_include_directories(naive_n05_dsa_batch_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_dsa_batch COMMAND naive_n05_dsa_batch_test)
        set_tests_properties(naive_n05_dsa_batch PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "BATCH DSA PASS")
        add_test(NAME naive_n05_dsa_wide_heads COMMAND naive_n05_dsa_batch_test wide_heads)
        set_tests_properties(naive_n05_dsa_wide_heads PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "WIDE HEAD DSA PASS")

        add_executable(naive_n05_fp4_vector_test test/basic/test_naive_n05_fp4_vector.cu)
        target_link_libraries(naive_n05_fp4_vector_test PRIVATE fastllm)
        set_target_properties(naive_n05_fp4_vector_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME naive_n05_fp4_vector COMMAND naive_n05_fp4_vector_test)
        set_tests_properties(naive_n05_fp4_vector PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)
        add_executable(naive_n05_fp4_kv_test test/basic/test_naive_n05_fp4_kv.cpp)
        target_link_libraries(naive_n05_fp4_kv_test PRIVATE fastllm)
        target_include_directories(naive_n05_fp4_kv_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_fp4_kv COMMAND naive_n05_fp4_kv_test)
        set_tests_properties(naive_n05_fp4_kv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "ALL FP4 DSA CHECKS PASSED")

        add_executable(naive_n05_fp8_kv_test test/basic/test_naive_n05_fp8_kv.cpp)
        target_link_libraries(naive_n05_fp8_kv_test PRIVATE fastllm)
        target_include_directories(naive_n05_fp8_kv_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_fp8_kv COMMAND naive_n05_fp8_kv_test)
        set_tests_properties(naive_n05_fp8_kv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "ALL FP8 CHECKS PASSED")
        add_test(NAME naive_n05_fp8_dsa_tp_online COMMAND naive_n05_fp8_kv_test tp_online)
        set_tests_properties(naive_n05_fp8_dsa_tp_online PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        add_test(NAME naive_n05_fp8_dsa_wide_heads COMMAND naive_n05_fp8_kv_test wide_heads)
        set_tests_properties(naive_n05_fp8_dsa_wide_heads PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "WIDE HEAD FP8 DSA PASS")

        add_executable(naive_n05_indexer_context_test test/basic/test_naive_n05_indexer_context.cpp)
        target_link_libraries(naive_n05_indexer_context_test PRIVATE fastllm)
        target_include_directories(naive_n05_indexer_context_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME naive_n05_indexer_context COMMAND naive_n05_indexer_context_test)
        set_tests_properties(naive_n05_indexer_context PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS [0-9]+ context-shard checks")

        add_test(NAME naive_n05_indexer_context_tree COMMAND naive_n05_indexer_context_test tree)
        set_tests_properties(naive_n05_indexer_context_tree PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS [0-9]+ context-shard checks")

        add_executable(naive_n05_fp8_conversion_test test/basic/test_naive_n05_fp8_conversion.cu)
        target_link_libraries(naive_n05_fp8_conversion_test PRIVATE fastllm)
        set_target_properties(naive_n05_fp8_conversion_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME naive_n05_fp8_conversion COMMAND naive_n05_fp8_conversion_test)
        set_tests_properties(naive_n05_fp8_conversion PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            PASS_REGULAR_EXPRESSION "FP8 CONVERSION PASS")

        add_executable(moe_source_ownership_test test/basic/test_cuda_moe_source_ownership.cpp)
        target_include_directories(moe_source_ownership_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(moe_source_ownership_test PRIVATE fastllm)
        add_test(NAME cuda_moe_source_ownership COMMAND moe_source_ownership_test)
        set_tests_properties(cuda_moe_source_ownership PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
            SKIP_RETURN_CODE 77 PASS_REGULAR_EXPRESSION "SOURCE_SLAB_PASS gpu=7")

        add_executable(v41_owner_verify_packet_test test/basic/test_v41_owner_verify_packet.cu)
        target_link_libraries(v41_owner_verify_packet_test PRIVATE fastllm)
        set_target_properties(v41_owner_verify_packet_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME v41_owner_verify_packet COMMAND v41_owner_verify_packet_test)
        set_tests_properties(v41_owner_verify_packet PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 60)

        add_executable(cuda_verify_multirow_test test/basic/test_cuda_verify_multirow.cu)
        target_link_libraries(cuda_verify_multirow_test PRIVATE fastllm)
        set_target_properties(cuda_verify_multirow_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_verify_multirow COMMAND cuda_verify_multirow_test)
        set_tests_properties(cuda_verify_multirow PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120
            PASS_REGULAR_EXPRESSION "VERIFY MULTIROW PASS")

        add_executable(cuda_norm_linear_adapter_test test/basic/test_cuda_norm_linear_adapter.cu)
        target_link_libraries(cuda_norm_linear_adapter_test PRIVATE fastllm)
        set_target_properties(cuda_norm_linear_adapter_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_norm_linear_adapter COMMAND cuda_norm_linear_adapter_test)
        set_tests_properties(cuda_norm_linear_adapter PROPERTIES LABELS cuda
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 90
            PASS_REGULAR_EXPRESSION "PASS norm linear Data adapter")

        add_executable(cuda_indexer_projection_test test/basic/test_cuda_indexer_projection.cu)
        target_link_libraries(cuda_indexer_projection_test PRIVATE fastllm)
        set_target_properties(cuda_indexer_projection_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_indexer_projection COMMAND cuda_indexer_projection_test)
        set_tests_properties(cuda_indexer_projection PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(cuda_decode_dense_adapter_test test/basic/test_cuda_decode_dense_adapter.cu)
        if ("src/devices/cuda/models/naive-n05-dense-sm90.cu" IN_LIST FASTLLM_CUDA_SM90_SOURCES)
            target_compile_definitions(cuda_decode_dense_adapter_test PRIVATE FASTLLM_ENABLE_NAIVE_DENSE_SM90)
        endif()
        target_include_directories(cuda_decode_dense_adapter_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(cuda_decode_dense_adapter_test PRIVATE fastllm)
        set_target_properties(cuda_decode_dense_adapter_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_decode_dense_adapter COMMAND cuda_decode_dense_adapter_test)
        set_tests_properties(cuda_decode_dense_adapter PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE TIMEOUT 90 PASS_REGULAR_EXPRESSION "PASS portable decode adapters and graph fallback")

        if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            add_executable(cuda_decode_image_fallback_test test/basic/test_cuda_decode_image_fallback.cu)
            target_link_libraries(cuda_decode_image_fallback_test PRIVATE fastllm)
            target_link_options(cuda_decode_image_fallback_test PRIVATE "LINKER:--wrap=cudaFuncGetAttributes")
            set_target_properties(cuda_decode_image_fallback_test PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "75-real")
            add_test(NAME cuda_decode_image_fallback COMMAND cuda_decode_image_fallback_test)
            set_tests_properties(cuda_decode_image_fallback PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
                RUN_SERIAL TRUE TIMEOUT 90 PASS_REGULAR_EXPRESSION "PASS decode image fallback")
        endif()

        # Raw CUDA operator tests deliberately do not link the FastLLM runtime.
        add_executable(cuda_low_latency_norm_linear_test
            test/basic/test_cuda_low_latency_norm_linear.cu
            src/devices/cuda/low_latency/norm_linear.cu)
        target_include_directories(cuda_low_latency_norm_linear_test PRIVATE include)
        target_link_libraries(cuda_low_latency_norm_linear_test PRIVATE Threads::Threads)
        set_target_properties(cuda_low_latency_norm_linear_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_low_latency_norm_linear COMMAND cuda_low_latency_norm_linear_test)
        set_tests_properties(cuda_low_latency_norm_linear PROPERTIES LABELS cuda
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS generic norm linear")


        add_executable(cuda_low_latency_blocks_test test/basic/test_cuda_low_latency_blocks.cu
            src/devices/cuda/low_latency/dense.cu)
        target_include_directories(cuda_low_latency_blocks_test PRIVATE include)
        target_compile_options(cuda_low_latency_blocks_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
        set_target_properties(cuda_low_latency_blocks_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_low_latency_blocks COMMAND cuda_low_latency_blocks_test)
        set_tests_properties(cuda_low_latency_blocks PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE TIMEOUT 180 PASS_REGULAR_EXPRESSION "PASS portable router and dense fusions")

        add_executable(cuda_low_latency_unavailable_test
            test/basic/test_cuda_low_latency_unavailable.cu src/devices/cuda/low_latency/dense.cu)
        target_include_directories(cuda_low_latency_unavailable_test PRIVATE include)
        target_compile_options(cuda_low_latency_unavailable_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
        set_target_properties(cuda_low_latency_unavailable_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "75-virtual")
        add_test(NAME cuda_low_latency_unavailable COMMAND cuda_low_latency_unavailable_test)
        set_tests_properties(cuda_low_latency_unavailable PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE TIMEOUT 60 PASS_REGULAR_EXPRESSION "PASS unavailable image rejected before launch")

        add_executable(cuda_bf16_workspace_test test/basic/test_cuda_bf16_workspace.cu)
        target_include_directories(cuda_bf16_workspace_test PRIVATE src/devices/cuda/linear)
        target_link_libraries(cuda_bf16_workspace_test PRIVATE cublasLt Threads::Threads)
        set_target_properties(cuda_bf16_workspace_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_bf16_workspace COMMAND cuda_bf16_workspace_test)
        set_tests_properties(cuda_bf16_workspace PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 150
            PASS_REGULAR_EXPRESSION "PASS independent captures")

        add_executable(cuda_qwen4_shared_expert_test test/basic/test_cuda_qwen4_shared_expert.cpp)
        target_link_libraries(cuda_qwen4_shared_expert_test PRIVATE fastllm)
        target_include_directories(cuda_qwen4_shared_expert_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_qwen4_shared_expert COMMAND cuda_qwen4_shared_expert_test)
        set_tests_properties(cuda_qwen4_shared_expert PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        if (USE_NUMAS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
            add_library(cuda_host_register_fault SHARED test/basic/cuda_host_register_fault.cpp)
            target_include_directories(cuda_host_register_fault PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            target_link_libraries(cuda_host_register_fault PRIVATE ${CMAKE_DL_LIBS})
            add_executable(cuda_mapped_host_test test/basic/test_cuda_mapped_host.cu)
            target_include_directories(cuda_mapped_host_test PRIVATE include)
            set_target_properties(cuda_mapped_host_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared)
            foreach(mode normal split failure)
                fastllm_add_checked_test(cuda_mapped_host_${mode} cuda_mapped_host_test "PASS mapped host" 120 --${mode})
                set_tests_properties(cuda_mapped_host_${mode} PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            endforeach()
            set_tests_properties(cuda_mapped_host_split PROPERTIES
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=16777216")
            set_tests_properties(cuda_mapped_host_failure PROPERTIES
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=0")
            fastllm_add_checked_test(numas_moe_pin_retry numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120)
            fastllm_add_checked_test(numas_moe_pin_failure numas_moe_batch_register_test "PASS: bounded NUMA arenas" 120 --pin-failure)
            set_tests_properties(numas_moe_pin_retry PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=1;LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=65536" LABELS cuda RUN_SERIAL TRUE)
            set_tests_properties(numas_moe_pin_failure PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=1;LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=0" LABELS cuda RUN_SERIAL TRUE)
            add_executable(cuda_hybrid_remote_test test/basic/test_cuda_hybrid_remote.cpp)
            target_link_libraries(cuda_hybrid_remote_test PRIVATE fastllm)
            target_include_directories(cuda_hybrid_remote_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cuda_hybrid_remote cuda_hybrid_remote_test
                "ALL_PASS remote hybrid transport" 180)
            set_tests_properties(cuda_hybrid_remote PROPERTIES LABELS cuda
                SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

            add_executable(cuda_standard_moe_mailbox_test test/basic/test_cuda_standard_moe_mailbox.cpp)
            target_link_libraries(cuda_standard_moe_mailbox_test PRIVATE fastllm)
            target_include_directories(cuda_standard_moe_mailbox_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cuda_standard_moe_mailbox cuda_standard_moe_mailbox_test "ALL_PASS" 240)
            fastllm_add_checked_test(cuda_standard_moe_numa_block128 cuda_standard_moe_mailbox_test "ALL_PASS" 120 --numa-block128)
            set_tests_properties(cuda_standard_moe_numa_block128 PROPERTIES LABELS "cuda;moe;numa"
                ENVIRONMENT "FT_THREADS=4;FASTLLM_DSV41_MOE_CACHE_MODE=gpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            set_tests_properties(cuda_standard_moe_mailbox PROPERTIES LABELS cuda
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
            fastllm_add_checked_test(cuda_standard_moe_pageable cuda_standard_moe_mailbox_test "ALL_PASS" 360)
            set_tests_properties(cuda_standard_moe_pageable PROPERTIES LABELS "cuda;hybrid"
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4;FT_PINNED_WEIGHT=0" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_standard_moe_placement_policy
                cuda_standard_moe_mailbox_test "ALL_PASS" 120 --placement-policy)
            set_tests_properties(cuda_standard_moe_placement_policy PROPERTIES LABELS cuda
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

            fastllm_add_checked_test(cuda_qwen4_mailbox_topk10
                cuda_standard_moe_mailbox_test "ALL_PASS" 360 --qwen-topk10)
            set_tests_properties(cuda_qwen4_mailbox_topk10 PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4"
                LABELS "cuda;hybrid" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

            fastllm_add_checked_test(cuda_qwen4_mailbox_cache_overlap
                cuda_standard_moe_mailbox_test "ALL_PASS" 360 --cache-overlap)
            set_tests_properties(cuda_qwen4_mailbox_cache_overlap PROPERTIES
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=4"
                LABELS "cuda;hybrid" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

            add_executable(numas_cuda_affinity_test test/basic/test_numas_cuda_affinity.cpp)
            target_link_libraries(numas_cuda_affinity_test PRIVATE fastllm)
            add_test(NAME numas_cuda_affinity COMMAND numas_cuda_affinity_test)
            set_tests_properties(numas_cuda_affinity PROPERTIES LABELS cuda
                ENVIRONMENT "FT_NUMAS=2;FT_THREADS=6" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)
        endif()

        add_executable(cuda_bf16_bias_multigpu_test test/basic/test_cuda_bf16_bias_multigpu.cpp)
        target_link_libraries(cuda_bf16_bias_multigpu_test PRIVATE fastllm)
        target_include_directories(cuda_bf16_bias_multigpu_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cuda_bf16_bias_multigpu COMMAND cuda_bf16_bias_multigpu_test)
        set_tests_properties(cuda_bf16_bias_multigpu PROPERTIES
            LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)

        add_executable(cuda_marlin_sm75_ldmatrix_test test/basic/test_cuda_marlin_sm75_ldmatrix.cu)
        target_include_directories(cuda_marlin_sm75_ldmatrix_test PRIVATE src/devices/cuda/moe/marlin_moe)
        set_target_properties(cuda_marlin_sm75_ldmatrix_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_marlin_sm75_ldmatrix COMMAND cuda_marlin_sm75_ldmatrix_test)
        set_tests_properties(cuda_marlin_sm75_ldmatrix PROPERTIES
            LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 30)

        add_executable(cuda_single_prefill_dispatch_test test/basic/test_cuda_single_prefill_dispatch.cu)
        target_include_directories(cuda_single_prefill_dispatch_test PRIVATE third_party)
        set_target_properties(cuda_single_prefill_dispatch_test PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${FASTLLM_CUDA_ARCHITECTURES}")
        add_test(NAME cuda_single_prefill_dispatch COMMAND cuda_single_prefill_dispatch_test)
        set_tests_properties(cuda_single_prefill_dispatch PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)

        add_executable(cudaFp8Sm75PrefillRegression test/ops/cudaFp8Sm75PrefillRegression.cu)
        target_link_libraries(cudaFp8Sm75PrefillRegression PRIVATE fastllm)
        set_target_properties(cudaFp8Sm75PrefillRegression PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        foreach(fp8_workspace_mb IN ITEMS 4 32 64 256)
            add_test(NAME cuda_fp8_sm75_prefill_${fp8_workspace_mb}m
                     COMMAND cudaFp8Sm75PrefillRegression)
            set_tests_properties(cuda_fp8_sm75_prefill_${fp8_workspace_mb}m PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                ENVIRONMENT "FT_FLOAT_WORKSPACE_SIZE=${fp8_workspace_mb}M;FASTLLM_CUDA_FP8_PREFILL_CUBLAS=1")
        endforeach()
        add_test(NAME cuda_fp8_sm75_prefill_disabled COMMAND cudaFp8Sm75PrefillRegression)
        set_tests_properties(cuda_fp8_sm75_prefill_disabled PROPERTIES
            LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            ENVIRONMENT "FT_FLOAT_WORKSPACE_SIZE=256M;FASTLLM_CUDA_FP8_PREFILL_CUBLAS=0")

        # Reuse the FP8 prefill suite for the SM80/86 extension and real MLP shapes.
        add_test(NAME cuda_fp8_mlp_prefill COMMAND cudaFp8Sm75PrefillRegression 0 mlp)
        set_tests_properties(cuda_fp8_mlp_prefill PROPERTIES
            LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            ENVIRONMENT "FT_FLOAT_WORKSPACE_SIZE=256M")

        add_executable(cudaFp8MarlinMultiRowRegression test/ops/cudaFp8MarlinMultiRowRegression.cu)
        target_link_libraries(cudaFp8MarlinMultiRowRegression PRIVATE fastllm)
        set_target_properties(cudaFp8MarlinMultiRowRegression PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_fp8_marlin_multirow COMMAND cudaFp8MarlinMultiRowRegression)
        set_tests_properties(cuda_fp8_marlin_multirow PROPERTIES
            LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(cudaNvfp4Sm75PrefillRegression test/ops/cudaNvfp4Sm75PrefillRegression.cu)
        target_link_libraries(cudaNvfp4Sm75PrefillRegression PRIVATE fastllm)
        set_target_properties(cudaNvfp4Sm75PrefillRegression PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        foreach(nvfp4_fp16_accum IN ITEMS 0 1)
            set(nvfp4_test_prefix cuda_nvfp4_sm75_prefill)
            if (nvfp4_fp16_accum)
                string(APPEND nvfp4_test_prefix _fp16)
            endif()
            foreach(nvfp4_workspace_mb IN ITEMS 4 32 256)
                add_test(NAME ${nvfp4_test_prefix}_${nvfp4_workspace_mb}m
                         COMMAND cudaNvfp4Sm75PrefillRegression)
                set_tests_properties(${nvfp4_test_prefix}_${nvfp4_workspace_mb}m PROPERTIES
                    LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                    ENVIRONMENT "FT_FLOAT_WORKSPACE_SIZE=${nvfp4_workspace_mb}M;FASTLLM_CUDA_FP8_PREFILL_CUBLAS=1;FASTLLM_CUDA_NVFP4_PREFILL_CUBLAS=1;FASTLLM_CUDA_NVFP4_PREFILL_FP16_ACCUM=${nvfp4_fp16_accum}")
            endforeach()
            add_test(NAME ${nvfp4_test_prefix}_disabled COMMAND cudaNvfp4Sm75PrefillRegression)
            set_tests_properties(${nvfp4_test_prefix}_disabled PROPERTIES
                LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                ENVIRONMENT "FT_FLOAT_WORKSPACE_SIZE=256M;FASTLLM_CUDA_FP8_PREFILL_CUBLAS=1;FASTLLM_CUDA_NVFP4_PREFILL_CUBLAS=0;FASTLLM_CUDA_NVFP4_PREFILL_FP16_ACCUM=${nvfp4_fp16_accum}")
        endforeach()

        add_executable(cudaGgufChunkedDequantRegression test/ops/cudaGgufChunkedDequantRegression.cu)
        target_link_libraries(cudaGgufChunkedDequantRegression PRIVATE fastllm)
        target_include_directories(cudaGgufChunkedDequantRegression PRIVATE src/devices/cuda)
        set_target_properties(cudaGgufChunkedDequantRegression PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_gguf_chunked_dequant COMMAND cudaGgufChunkedDequantRegression)
        set_tests_properties(cuda_gguf_chunked_dequant PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)

        foreach(cache_test IN ITEMS expert_cache ordered_reduce record_copy)
            add_executable(cuda_${cache_test}_test test/basic/test_cuda_${cache_test}.cu)
            target_include_directories(cuda_${cache_test}_test PRIVATE include/devices/cuda)
            set_target_properties(cuda_${cache_test}_test PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_${cache_test} COMMAND cuda_${cache_test}_test)
            set_tests_properties(cuda_${cache_test} PROPERTIES LABELS cuda)
        endforeach()

        foreach(kda_test IN ITEMS conv prefill)
            add_executable(cuda_kda_${kda_test}_test test/basic/test_cuda_kda_${kda_test}.cu)
            target_link_libraries(cuda_kda_${kda_test}_test PRIVATE fastllm)
            set_target_properties(cuda_kda_${kda_test}_test PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_kda_${kda_test} COMMAND cuda_kda_${kda_test}_test)
            set_tests_properties(cuda_kda_${kda_test} PROPERTIES
                LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 300)
        endforeach()

        add_executable(cuda_mxfp4_marlin_tp_test test/basic/test_cuda_mxfp4_marlin_tp.cu)
        target_link_libraries(cuda_mxfp4_marlin_tp_test PRIVATE fastllm)
        set_target_properties(cuda_mxfp4_marlin_tp_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_mxfp4_marlin_tp COMMAND cuda_mxfp4_marlin_tp_test)
        set_tests_properties(cuda_mxfp4_marlin_tp PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 120)

        add_executable(cuda_sm75_fp8_marlin_moe_test test/basic/test_cuda_sm75_fp8_marlin_moe.cu)
        target_link_libraries(cuda_sm75_fp8_marlin_moe_test PRIVATE fastllm)
        set_target_properties(cuda_sm75_fp8_marlin_moe_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_sm75_fp8_marlin_moe COMMAND cuda_sm75_fp8_marlin_moe_test)
        set_tests_properties(cuda_sm75_fp8_marlin_moe PROPERTIES
            LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 120 FAIL_REGULAR_EXPRESSION "FastLLM Error:")

        add_executable(cuda_nvfp4_marlin_moe_test test/basic/test_cuda_nvfp4_marlin_moe.cu)
        target_link_libraries(cuda_nvfp4_marlin_moe_test PRIVATE fastllm)
        set_target_properties(cuda_nvfp4_marlin_moe_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_nvfp4_marlin_moe COMMAND cuda_nvfp4_marlin_moe_test)
        set_tests_properties(cuda_nvfp4_marlin_moe PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        if ("src/devices/cuda/moe/fastllm-nvfp4-tma-moe-sm120.cu" IN_LIST FASTLLM_CUDA_SM120_SOURCES)
            add_test(NAME cuda_nvfp4_single_expert_layout COMMAND cuda_nvfp4_marlin_moe_test --single-expert-layout)
            set_tests_properties(cuda_nvfp4_single_expert_layout PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        endif()
        add_test(NAME cuda_nvfp4_marlin_block16_shard COMMAND cuda_nvfp4_marlin_moe_test --block16-shard)
        set_tests_properties(cuda_nvfp4_marlin_block16_shard PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        add_executable(cuda_nvfp4_block16_experts_test test/basic/test_cuda_block16_experts.cu)
        target_link_libraries(cuda_nvfp4_block16_experts_test PRIVATE fastllm)
        set_target_properties(cuda_nvfp4_block16_experts_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_nvfp4_block16_experts COMMAND cuda_nvfp4_block16_experts_test)
        set_tests_properties(cuda_nvfp4_block16_experts PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        add_test(NAME cuda_nvfp4_marlin_clamped_native COMMAND cuda_nvfp4_marlin_moe_test --clamped-native)
        set_tests_properties(cuda_nvfp4_marlin_clamped_native PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        add_test(NAME cuda_nvfp4_marlin_grouped_rows
            COMMAND cuda_nvfp4_marlin_moe_test --grouped-rows)
        set_tests_properties(cuda_nvfp4_marlin_grouped_rows PROPERTIES
            LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Grouped rows PASS")
        add_test(NAME cuda_nvfp4_marlin_cross_device_rows
            COMMAND cuda_nvfp4_marlin_moe_test --cross-device-rows)
        set_tests_properties(cuda_nvfp4_marlin_cross_device_rows PROPERTIES
            LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Cross-device grouped rows PASS")

        add_executable(cuda_nvfp4_compact_moe_test test/basic/test_cuda_nvfp4_compact_moe.cu)
        target_link_libraries(cuda_nvfp4_compact_moe_test PRIVATE fastllm)
        set_target_properties(cuda_nvfp4_compact_moe_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_nvfp4_compact_moe COMMAND cuda_nvfp4_compact_moe_test)
        set_tests_properties(cuda_nvfp4_compact_moe PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

        if (NOT USE_ROCM)
            add_executable(cuda_host_nvfp4_graph_test test/basic/test_cuda_host_nvfp4_graph.cpp)
            target_link_libraries(cuda_host_nvfp4_graph_test PRIVATE fastllm ${FASTLLM_TEST_CUDART})
            target_include_directories(cuda_host_nvfp4_graph_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME cuda_host_nvfp4_graph COMMAND cuda_host_nvfp4_graph_test)
            set_tests_properties(cuda_host_nvfp4_graph PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        endif()

        add_executable(cuda_moe_cache_test test/basic/test_cuda_moe_cache.cu)
        target_link_libraries(cuda_moe_cache_test PRIVATE fastllm)
        set_target_properties(cuda_moe_cache_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_moe_cache COMMAND cuda_moe_cache_test)
        set_tests_properties(cuda_moe_cache PROPERTIES LABELS cuda)
        add_test(NAME cuda_moe_cache_compact COMMAND cuda_moe_cache_test --compact)
        fastllm_add_checked_test(cuda_moe_shared_prefill cuda_moe_cache_test "ALL_PASS shared prefill" 180 --prefill)
        fastllm_add_checked_test(cuda_moe_shared_prefill_model_shape cuda_moe_cache_test "ALL_PASS shared prefill model shape" 180 --prefill-model-shape)
        set_tests_properties(cuda_moe_shared_prefill cuda_moe_shared_prefill_model_shape PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_moe_shared_prefill_pageable cuda_moe_cache_test "ALL_PASS shared prefill" 180 --prefill)
        fastllm_add_checked_test(cuda_moe_shared_prefill_model_shape_pageable cuda_moe_cache_test "ALL_PASS shared prefill model shape" 180 --prefill-model-shape)
        set_tests_properties(cuda_moe_shared_prefill_pageable cuda_moe_shared_prefill_model_shape_pageable PROPERTIES
            LABELS "cuda;hybrid" RUN_SERIAL TRUE ENVIRONMENT "FT_PINNED_WEIGHT=0")

        set_tests_properties(cuda_moe_cache_compact PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_host_upload_test test/basic/test_cuda_host_upload.cu)
        target_include_directories(cuda_host_upload_test PRIVATE include)
        target_link_libraries(cuda_host_upload_test PRIVATE Threads::Threads)
        set_target_properties(cuda_host_upload_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared LINKER_LANGUAGE CXX)
        fastllm_add_checked_test(cuda_host_upload cuda_host_upload_test "PASS pageable upload" 120)
        set_tests_properties(cuda_host_upload PROPERTIES LABELS cuda RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        if (TARGET cuda_host_register_fault)
            fastllm_add_checked_test(cuda_host_upload_unpinned cuda_host_upload_test "PASS pageable upload" 120)
            set_tests_properties(cuda_host_upload_unpinned PROPERTIES LABELS cuda RUN_SERIAL TRUE
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_HOST_ALLOC_MAX_BYTES=0")
        endif()
        if (TARGET cuda_host_register_fault AND TARGET cuda_standard_moe_mailbox_test)
            fastllm_add_checked_test(cuda_standard_moe_pin_failure cuda_standard_moe_mailbox_test "ALL_PASS" 360)
            set_tests_properties(cuda_standard_moe_pin_failure PROPERTIES LABELS "cuda;hybrid" RUN_SERIAL TRUE
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=1;FASTLLM_TEST_HOST_ALLOC_MAX_BYTES=268435456;FT_NUMAS=1;FT_THREADS=4")
        endif()

        add_executable(cuda_shared_weight_upload_test test/basic/test_cuda_shared_weight_upload.cu)
        target_link_libraries(cuda_shared_weight_upload_test PRIVATE fastllm)
        set_target_properties(cuda_shared_weight_upload_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared)
        add_test(NAME cuda_shared_weight_upload COMMAND cuda_shared_weight_upload_test)
        if (TARGET cuda_host_register_fault)
            fastllm_add_checked_test(cuda_shared_weight_upload_registered cuda_shared_weight_upload_test
                "ALL_PASS shared auxiliary DMA across registrations" 120 --registered-auxiliary)
            set_tests_properties(cuda_shared_weight_upload_registered PROPERTIES LABELS cuda RUN_SERIAL TRUE
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=16777216")
        endif()
        set_tests_properties(cuda_shared_weight_upload PROPERTIES LABELS "cuda;moe;numa" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

        if (FASTLLM_CUDA_SM120_SOURCES)
            add_executable(cuda_draft_fp8_head_test test/basic/test_cuda_draft_fp8_head.cu)
            target_link_libraries(cuda_draft_fp8_head_test PRIVATE fastllm)
            set_target_properties(cuda_draft_fp8_head_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_draft_fp8_head COMMAND cuda_draft_fp8_head_test)
            set_tests_properties(cuda_draft_fp8_head PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()

        add_executable(cuda_small_projection_test test/basic/test_cuda_small_projection.cu)
        target_link_libraries(cuda_small_projection_test PRIVATE fastllm)
        set_target_properties(cuda_small_projection_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_small_projection COMMAND cuda_small_projection_test)
        set_tests_properties(cuda_small_projection PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

        add_executable(cuda_projection_batch_test test/basic/test_cuda_projection_batch.cu)
        target_link_libraries(cuda_projection_batch_test PRIVATE fastllm)
        set_target_properties(cuda_projection_batch_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_projection_batch COMMAND cuda_projection_batch_test)
        set_tests_properties(cuda_projection_batch PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

        add_executable(cuda_dsv41_compact_projections_test test/basic/test_cuda_dsv41_compact_projections.cu)
        target_link_libraries(cuda_dsv41_compact_projections_test PRIVATE fastllm)
        set_target_properties(cuda_dsv41_compact_projections_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_dsv41_compact_projections COMMAND cuda_dsv41_compact_projections_test)
        set_tests_properties(cuda_dsv41_compact_projections PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        if (FASTLLM_DSV41_FLASHINFER_ENABLED)
            add_executable(cuda_dsv41_flashinfer_test test/basic/test_cuda_dsv41_flashinfer.cu)
            target_link_libraries(cuda_dsv41_flashinfer_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_flashinfer_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            fastllm_add_checked_test(cuda_dsv41_flashinfer cuda_dsv41_flashinfer_test "FLASHINFER_PASS" 300)
            set_tests_properties(cuda_dsv41_flashinfer PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        endif()

        if (NOT USE_ROCM)
            add_executable(cuda_dsv41_hc_graph_test test/basic/test_cuda_dsv41_hc_graph.cu)
            target_link_libraries(cuda_dsv41_hc_graph_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_hc_graph_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            fastllm_add_checked_test(cuda_dsv41_hc_graph cuda_dsv41_hc_graph_test "HC_GRAPH_PASS" 180)
            set_tests_properties(cuda_dsv41_hc_graph PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        endif()

        add_executable(cuda_bfloat16_silu_test test/basic/test_cuda_bfloat16_silu.cu)
        target_link_libraries(cuda_bfloat16_silu_test PRIVATE fastllm)
        set_target_properties(cuda_bfloat16_silu_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_bfloat16_silu cuda_bfloat16_silu_test
            "PASS device=0 BF16 values=65536" 180)
        set_tests_properties(cuda_bfloat16_silu PROPERTIES LABELS "cuda;moe" RUN_SERIAL TRUE)

        add_executable(cuda_mxfp4_linear_test test/basic/test_cuda_mxfp4_linear.cu)
        target_link_libraries(cuda_mxfp4_linear_test PRIVATE fastllm)
        set_target_properties(cuda_mxfp4_linear_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_mxfp4_linear cuda_mxfp4_linear_test
            "PASS MXFP4 linear CPU/CUDA exact" 180)
        set_tests_properties(cuda_mxfp4_linear PROPERTIES LABELS "cuda;moe" RUN_SERIAL TRUE)

        if (USE_NUMAS)
            add_executable(cuda_dsv41_moe_cache_test test/basic/test_cuda_dsv41_moe_cache.cu)
            target_link_libraries(cuda_dsv41_moe_cache_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_moe_cache_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_dsv41_moe_cache COMMAND cuda_dsv41_moe_cache_test)
            fastllm_add_checked_test(cuda_dsv41_numas_prefill cuda_dsv41_moe_cache_test
                "NUMAS_PREFILL_PASS" 180 --numas-prefill)
            fastllm_add_checked_test(cuda_dsv41_fp8_numas_prefill cuda_dsv41_moe_cache_test
                "NUMAS_PREFILL_PASS" 180 --fp8 --numas-prefill)
            set_tests_properties(cuda_dsv41_numas_prefill cuda_dsv41_fp8_numas_prefill PROPERTIES
                LABELS "cuda;moe;numa" RUN_SERIAL TRUE
                ENVIRONMENT "OMP_NUM_THREADS=1;FT_NUMAS=1;FT_THREADS=4")
            add_test(NAME cuda_dsv41_moe_resident_budget COMMAND cuda_dsv41_moe_cache_test --resident-budget-only)
            set_tests_properties(cuda_dsv41_moe_resident_budget PROPERTIES
                LABELS "cuda;moe;numa" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180
                ENVIRONMENT "OMP_NUM_THREADS=1;FT_NUMAS=1;FT_THREADS=8")
            if (NOT USE_ROCM AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.7)
                fastllm_add_checked_test(cuda_dsv41_moe_mailbox cuda_dsv41_moe_cache_test
                    "MAILBOX_CHAIN_PASS" 180 --mailbox)
                fastllm_add_checked_test(cuda_dsv41_moe_fullgraph cuda_dsv41_moe_cache_test
                    "FULL_GRAPH_CHAIN_PASS" 180 --fullgraph)
                fastllm_add_checked_test(cuda_dsv41_moe_pp_fullgraph cuda_dsv41_moe_cache_test
                    "PP_MAILBOX_GRAPH_PASS" 180 --pp-fullgraph)
                fastllm_add_checked_test(cuda_dsv41_moe_pure_fullgraph cuda_dsv41_moe_cache_test
                    "PP_MAILBOX_GRAPH_PASS" 180 --dual --pure-fullgraph)
                set_tests_properties(cuda_dsv41_moe_pp_fullgraph cuda_dsv41_moe_pure_fullgraph PROPERTIES
                    LABELS "cuda;moe;numa;multigpu" RUN_SERIAL TRUE
                    ENVIRONMENT "OMP_NUM_THREADS=1;FT_NUMAS=1;FT_THREADS=8")
                fastllm_add_checked_test(cuda_dsv41_moe_pageable_fullgraph cuda_dsv41_moe_cache_test
                    "FULL_GRAPH_CHAIN_PASS" 240 --fullgraph --pageable)
                set_tests_properties(cuda_dsv41_moe_pageable_fullgraph PROPERTIES
                    LABELS "cuda;moe;numa" RUN_SERIAL TRUE ENVIRONMENT "OMP_NUM_THREADS=1;FT_PINNED_WEIGHT=0")
                set_tests_properties(cuda_dsv41_moe_mailbox cuda_dsv41_moe_fullgraph PROPERTIES
                    LABELS "cuda;moe;numa" RUN_SERIAL TRUE ENVIRONMENT "OMP_NUM_THREADS=1")
            endif()
            add_executable(cuda_dsv41_mxfp4_resident_test test/basic/test_cuda_dsv41_mxfp4_resident.cu)
            target_link_libraries(cuda_dsv41_mxfp4_resident_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_mxfp4_resident_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_dsv41_mxfp4_resident COMMAND cuda_dsv41_mxfp4_resident_test)
            set_tests_properties(cuda_dsv41_mxfp4_resident PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

            add_executable(cuda_dsv41_mxfp4_grouped_test test/basic/test_cuda_dsv41_mxfp4_grouped.cu)
            target_link_libraries(cuda_dsv41_mxfp4_grouped_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_mxfp4_grouped_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_dsv41_mxfp4_grouped COMMAND cuda_dsv41_mxfp4_grouped_test)
            set_tests_properties(cuda_dsv41_mxfp4_grouped PROPERTIES LABELS "cuda;triton" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            add_executable(cuda_dsv41_mxfp4_grouped_batch_test test/basic/test_cuda_dsv41_mxfp4_grouped_batch.cu)
            target_link_libraries(cuda_dsv41_mxfp4_grouped_batch_test PRIVATE fastllm)
            set_target_properties(cuda_dsv41_mxfp4_grouped_batch_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_dsv41_mxfp4_grouped_batch COMMAND cuda_dsv41_mxfp4_grouped_batch_test)
            add_test(NAME cuda_dsv41_mxfp4_grouped_batch_draft COMMAND cuda_dsv41_mxfp4_grouped_batch_test --draft)
            add_test(NAME cuda_dsv41_mxfp4_grouped_batch_capacity COMMAND cuda_dsv41_mxfp4_grouped_batch_test --capacity-only)
            add_test(NAME cuda_dsv41_mxfp4_grouped_batch_draft_capacity COMMAND cuda_dsv41_mxfp4_grouped_batch_test --draft --capacity-only)
            set_tests_properties(cuda_dsv41_mxfp4_grouped_batch cuda_dsv41_mxfp4_grouped_batch_draft
                PROPERTIES LABELS "cuda;triton" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
            set_tests_properties(cuda_dsv41_mxfp4_grouped_batch_capacity cuda_dsv41_mxfp4_grouped_batch_draft_capacity
                PROPERTIES LABELS "cuda;triton;large_memory" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
            fastllm_add_checked_test(cuda_dsv41_moe_prefill cuda_dsv41_moe_cache_test "COMMON_PREFILL_PASS" 180 --prefill)
            fastllm_add_checked_test(cuda_dsv41_fp8_moe_prefill cuda_dsv41_moe_cache_test "COMMON_PREFILL_PASS" 180 --fp8 --prefill)
            set_tests_properties(cuda_dsv41_moe_prefill cuda_dsv41_fp8_moe_prefill PROPERTIES LABELS cuda RUN_SERIAL TRUE)

            set_tests_properties(cuda_dsv41_moe_cache PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_dsv41_fp8_moe_cache cuda_dsv41_moe_cache_test "ALL_PASS V4.1:" 180 --fp8)
            add_executable(cuda_glm5_moe_cache_test test/basic/test_cuda_glm5_moe_cache.cu)
            target_link_libraries(cuda_glm5_moe_cache_test PRIVATE fastllm)
            set_target_properties(cuda_glm5_moe_cache_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            fastllm_add_checked_test(host_standard_moe_cache_unbound cuda_moe_cache_test "ALL_PASS unbound" 300 --unbound)
            set_tests_properties(host_standard_moe_cache_unbound PROPERTIES
                ENVIRONMENT "FT_NUMAS=2;FT_THREADS=8;FT_GPU_PREFILL=0" LABELS cuda RUN_SERIAL TRUE)
            foreach(format nvfp4 fp8)
                set(host_format_args)
                if(format STREQUAL "fp8")
                    list(APPEND host_format_args --fp8)
                endif()
                foreach(mode frequency prefill verify no-cache)
                    set(host_case host_glm5_${format}_${mode}_unbound)
                    fastllm_add_checked_test(${host_case} cuda_glm5_moe_cache_test "GLM.*cache:" 180
                        --unbound --${mode} ${host_format_args})
                    set_tests_properties(${host_case} PROPERTIES
                        ENVIRONMENT "FT_NUMAS=2;FT_THREADS=8;FT_GPU_PREFILL=0" LABELS cuda RUN_SERIAL TRUE)
                endforeach()
            endforeach()
            add_test(NAME cuda_glm5_moe_cache COMMAND cuda_glm5_moe_cache_test)
            set_tests_properties(cuda_glm5_moe_cache PROPERTIES LABELS cuda RUN_SERIAL TRUE)
            fastllm_add_checked_test(cuda_glm5_moe_frequency cuda_glm5_moe_cache_test "GLM compact NVFP4 cache:" 120 --frequency)
            fastllm_add_checked_test(cuda_glm5_moe_no_cache cuda_glm5_moe_cache_test "GLM compact NVFP4 cache:" 120 --no-cache)
            fastllm_add_checked_test(cuda_glm5_moe_prefill cuda_glm5_moe_cache_test "GLM compact NVFP4 cache:" 120 --prefill)
            fastllm_add_checked_test(cuda_glm5_moe_verify cuda_glm5_moe_cache_test "GLM verify:" 120 --verify)
            fastllm_add_checked_test(cuda_glm5_moe_verify_no_cache cuda_glm5_moe_cache_test "GLM verify:" 120 --verify --no-cache)
            fastllm_add_checked_test(cuda_glm5_fp8_moe_cache cuda_glm5_moe_cache_test "GLM FP8 cache:" 120 --fp8)
            fastllm_add_checked_test(cuda_glm5_fp8_moe_frequency cuda_glm5_moe_cache_test "GLM FP8 cache:" 120 --fp8 --frequency)
            fastllm_add_checked_test(cuda_glm5_fp8_moe_prefill cuda_glm5_moe_cache_test "GLM prefill:" 120 --fp8 --prefill)
            fastllm_add_checked_test(cuda_glm5_fp8_moe_verify cuda_glm5_moe_cache_test "GLM verify:" 120 --fp8 --verify)
            fastllm_add_checked_test(cuda_glm5_fp8_moe_verify_no_cache cuda_glm5_moe_cache_test "GLM verify:" 120 --fp8 --verify --no-cache)
            set_tests_properties(cuda_glm5_moe_frequency cuda_glm5_moe_no_cache cuda_glm5_moe_prefill
                cuda_glm5_moe_verify cuda_glm5_moe_verify_no_cache
                cuda_glm5_fp8_moe_cache cuda_glm5_fp8_moe_frequency cuda_glm5_fp8_moe_prefill
                cuda_glm5_fp8_moe_verify cuda_glm5_fp8_moe_verify_no_cache cuda_dsv41_fp8_moe_cache PROPERTIES
                LABELS "cuda;moe;numa" RUN_SERIAL TRUE ENVIRONMENT "FT_NUMAS=1;FT_THREADS=8")

            add_executable(cuda_glm5_gguf_cache_test test/basic/test_cuda_glm5_gguf_cache.cpp)
            target_link_libraries(cuda_glm5_gguf_cache_test PRIVATE fastllm)
            target_include_directories(cuda_glm5_gguf_cache_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            fastllm_add_checked_test(cuda_glm5_gguf_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF cache" 120)
            fastllm_add_checked_test(cuda_glm5_gguf_pp_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF cache" 120 --pp-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_pp_frequency cuda_glm5_gguf_cache_test "PASS: GLM GGUF cache" 120 --pp-frequency)
            fastllm_add_checked_test(cuda_glm5_gguf_packed_iq cuda_glm5_gguf_cache_test "PASS: GLM GGUF packed IQ" 180 --packed-iq)
            fastllm_add_checked_test(cuda_glm5_gguf_tp_batch cuda_glm5_gguf_cache_test "PASS: GLM TP batch" 180 --tp-batch)
            fastllm_add_checked_test(cuda_glm5_gguf_iq4_down cuda_glm5_gguf_cache_test "PASS: IQ4_XS TP down" 60 --iq4-down)
            fastllm_add_checked_test(cuda_glm5_gguf_frequency cuda_glm5_gguf_cache_test "PASS: GLM GGUF cache" 120 --frequency)
            fastllm_add_checked_test(cuda_glm5_gguf_no_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF cache" 120 --no-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_verify cuda_glm5_gguf_cache_test "PASS: GLM GGUF verify" 180 --verify)
            fastllm_add_checked_test(cuda_glm5_gguf_verify_no_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF verify" 180 --verify-no-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_verify_full_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF verify" 180 --verify-full-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_resident cuda_glm5_gguf_cache_test "PASS: GLM GGUF resident" 120 --resident)
            fastllm_add_checked_test(cuda_glm5_gguf_host_prefill cuda_glm5_gguf_cache_test "PASS: GLM GGUF streamed prefill" 180 --host-prefill)
            fastllm_add_checked_test(cuda_glm5_gguf_host_prefill_no_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF streamed prefill" 180 --host-prefill-no-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_ep_cache cuda_glm5_gguf_cache_test "PASS: GLM GGUF EP cache" 180 --ep-cache)
            fastllm_add_checked_test(cuda_glm5_gguf_ep_prefill cuda_glm5_gguf_cache_test "PASS: GLM GGUF EP prefill" 180 --ep-prefill)
            fastllm_add_checked_test(cuda_glm5_gguf_ep_numa_prefill cuda_glm5_gguf_cache_test "PASS: GLM GGUF EP prefill" 180 --ep-numa-prefill)
            set_tests_properties(cuda_glm5_gguf_cache cuda_glm5_gguf_pp_cache cuda_glm5_gguf_pp_frequency cuda_glm5_gguf_packed_iq cuda_glm5_gguf_tp_batch
                cuda_glm5_gguf_iq4_down cuda_glm5_gguf_frequency cuda_glm5_gguf_no_cache
                cuda_glm5_gguf_verify cuda_glm5_gguf_verify_no_cache cuda_glm5_gguf_verify_full_cache
                cuda_glm5_gguf_resident cuda_glm5_gguf_host_prefill cuda_glm5_gguf_host_prefill_no_cache
                cuda_glm5_gguf_ep_cache cuda_glm5_gguf_ep_prefill
                cuda_glm5_gguf_ep_numa_prefill PROPERTIES LABELS "cuda;gguf" RUN_SERIAL TRUE
                ENVIRONMENT "FT_NUMAS=1;FT_THREADS=8")

        endif()



        if ("src/devices/cuda/linear/fastllm-linear-fp8-perchannel-sm90.cu" IN_LIST FASTLLM_CUDA_SM90_SOURCES)
            add_executable(cuda_fp8_perchannel_w8a16_test test/basic/test_cuda_fp8_perchannel_w8a16.cu)
            target_link_libraries(cuda_fp8_perchannel_w8a16_test PRIVATE fastllm Threads::Threads)
            add_test(NAME cuda_fp8_perchannel_w8a16 COMMAND cuda_fp8_perchannel_w8a16_test)
            set_tests_properties(cuda_fp8_perchannel_w8a16 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endif()

        add_executable(cuda_fp8_perchannel_test test/basic/test_cuda_fp8_perchannel.cu)
        target_link_libraries(cuda_fp8_perchannel_test PRIVATE fastllm)
        set_target_properties(cuda_fp8_perchannel_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_fp8_perchannel COMMAND cuda_fp8_perchannel_test)
        set_tests_properties(cuda_fp8_perchannel PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(nccl_allgatherv_test test/basic/test_nccl_allgatherv.cu)
        target_link_libraries(nccl_allgatherv_test PRIVATE fastllm Threads::Threads)
        set_target_properties(nccl_allgatherv_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        foreach(ALLGATHERV_RANKS 2 4 8)
            add_test(NAME nccl_allgatherv_${ALLGATHERV_RANKS} COMMAND nccl_allgatherv_test ${ALLGATHERV_RANKS})
            set_tests_properties(nccl_allgatherv_${ALLGATHERV_RANKS}
                PROPERTIES LABELS "cuda;multigpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
        endforeach()

        add_executable(cuda_fp8_row_test test/basic/test_cuda_fp8_row.cu)
        target_link_libraries(cuda_fp8_row_test PRIVATE fastllm)
        set_target_properties(cuda_fp8_row_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_fp8_row COMMAND cuda_fp8_row_test)
        set_tests_properties(cuda_fp8_row PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(cuda_quantize_selected_rows_test test/basic/test_cuda_quantize_selected_rows.cu)
        target_link_libraries(cuda_quantize_selected_rows_test PRIVATE fastllm)
        set_target_properties(cuda_quantize_selected_rows_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_quantize_selected_rows COMMAND cuda_quantize_selected_rows_test)
        set_tests_properties(cuda_quantize_selected_rows PROPERTIES LABELS "cuda;gguf" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        if (UNIX AND FASTLLM_CUTLASS_FP8_SM120_ENABLED AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_executable(cuda_fp8_verify_logits_test test/basic/test_cuda_fp8_verify_logits.cu)
            target_link_libraries(cuda_fp8_verify_logits_test PRIVATE fastllm)
            set_target_properties(cuda_fp8_verify_logits_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            add_test(NAME cuda_fp8_verify_logits COMMAND cuda_fp8_verify_logits_test)
            set_tests_properties(cuda_fp8_verify_logits PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()
        add_executable(cuda_rmsnorm_small_linear_test test/basic/test_cuda_rmsnorm_small_linear.cu)
        target_link_libraries(cuda_rmsnorm_small_linear_test PRIVATE fastllm)
        set_target_properties(cuda_rmsnorm_small_linear_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_rmsnorm_small_linear COMMAND cuda_rmsnorm_small_linear_test)
        set_tests_properties(cuda_rmsnorm_small_linear PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(cuda_rmsnorm_decode_test test/basic/test_cuda_rmsnorm_decode.cu)
        target_link_libraries(cuda_rmsnorm_decode_test PRIVATE fastllm)
        set_target_properties(cuda_rmsnorm_decode_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_rmsnorm_decode COMMAND cuda_rmsnorm_decode_test)
        set_tests_properties(cuda_rmsnorm_decode PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(disk_mxfp4_marlin_test test/basic/test_disk_mxfp4_marlin.cu)
        target_link_libraries(disk_mxfp4_marlin_test PRIVATE fastllm)
        set_target_properties(disk_mxfp4_marlin_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME disk_mxfp4_marlin COMMAND disk_mxfp4_marlin_test)
        set_tests_properties(disk_mxfp4_marlin PROPERTIES
            LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)

        add_executable(cuda_nvfp4_fused_test test/basic/test_cuda_nvfp4_fused.cu)
        # Baseline/candidate numerical comparison uses separate processes:
        # cuda_nvfp4_sm75_decode_test GPU write|check REFERENCE_DIR [quick]
        add_executable(cuda_nvfp4_sm75_decode_test test/basic/test_cuda_nvfp4_sm75_decode.cu)
        target_link_libraries(cuda_nvfp4_sm75_decode_test PRIVATE fastllm)
        set_target_properties(cuda_nvfp4_sm75_decode_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_executable(cuda_greedy_typed_test test/basic/test_cuda_greedy_typed.cu)
        target_link_libraries(cuda_greedy_typed_test PRIVATE fastllm)
        set_target_properties(cuda_greedy_typed_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_greedy_typed cuda_greedy_typed_test "PASS device=" 600)
        set_tests_properties(cuda_greedy_typed PROPERTIES LABELS cuda RUN_SERIAL TRUE
            ENVIRONMENT "SKIP_GREEDY_GRAPH=1;FASTLLM_CUDA_GRAPH=0")
        add_executable(cuda_dflash_sm75_test test/basic/test_cuda_dflash_sm75.cu)
        target_link_libraries(cuda_dflash_sm75_test PRIVATE fastllm)
        set_target_properties(cuda_dflash_sm75_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_dflash_sm75 cuda_dflash_sm75_test "PASS DFlash SM75 attention" 600)
        set_tests_properties(cuda_dflash_sm75 PROPERTIES LABELS cuda RUN_SERIAL TRUE
            ENVIRONMENT "FASTLLM_CUDA_GRAPH=0")

        foreach(dflash_test IN ITEMS attention rope)
            add_executable(cuda_dflash_${dflash_test}_test test/basic/test_cuda_dflash_${dflash_test}.cu)
            target_link_libraries(cuda_dflash_${dflash_test}_test PRIVATE fastllm)
            set_target_properties(cuda_dflash_${dflash_test}_test PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        endforeach()
        fastllm_add_checked_test(cuda_dflash_attention cuda_dflash_attention_test "PASS DFlash attention" 600)
        fastllm_add_checked_test(cuda_dflash_rope cuda_dflash_rope_test "ALL_PASS cases=" 600)
        set_tests_properties(cuda_dflash_attention cuda_dflash_rope PROPERTIES
            LABELS cuda RUN_SERIAL TRUE)

        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            add_executable(cuda_dflash_graph_test test/basic/test_cuda_dflash_graph.cu)
            # fastllm is an OBJECT library. ELF link wrapping lets this test
            # observe real CUDA graph calls without production instrumentation.
            target_link_libraries(cuda_dflash_graph_test PRIVATE fastllm
                "-Wl,--wrap=cudaGraphInstantiate"
                "-Wl,--wrap=cudaGraphLaunch"
                "-Wl,--wrap=cudaGraphExecDestroy")
            set_target_properties(cuda_dflash_graph_test PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            fastllm_add_checked_test(cuda_dflash_graph cuda_dflash_graph_test "ALL_PASS full draft graph lifecycle" 600)
            fastllm_add_checked_test(cuda_dflash_graph_partial cuda_dflash_graph_test "ALL_PASS full draft graph lifecycle" 600)
            set_tests_properties(cuda_dflash_graph cuda_dflash_graph_partial PROPERTIES LABELS cuda RUN_SERIAL TRUE
                ENVIRONMENT "FASTLLM_CUDA_DFLASH_IMPLICIT_ATTENTION=1;FASTLLM_CUDA_DFLASH_FUSED_CONV=1;FASTLLM_CUDA_DFLASH_FUSED_QKV_PREPARE=1;FASTLLM_CUDA_DFLASH_FUSED_GATEUP_PREPARE=1")
            set_property(TEST cuda_dflash_graph APPEND PROPERTY ENVIRONMENT "FASTLLM_DFLASH_ATTENTION=1")
            set_property(TEST cuda_dflash_graph_partial APPEND PROPERTY ENVIRONMENT "FASTLLM_DFLASH_ATTENTION=0")
        else()
            message(STATUS "DFlash graph execution-observation test requires Linux ELF link wrapping")
        endif()

        target_link_libraries(cuda_nvfp4_fused_test PRIVATE fastllm)
        set_target_properties(cuda_nvfp4_fused_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_nvfp4_fused cuda_nvfp4_fused_test "PASS" 600)
        set_tests_properties(cuda_nvfp4_fused PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_nvfp4_swiglu_sm75 cuda_nvfp4_fused_test "PASS" 600 sm75-swiglu)
        set_tests_properties(cuda_nvfp4_swiglu_sm75 PROPERTIES
            LABELS cuda RUN_SERIAL TRUE
            ENVIRONMENT "FASTLLM_CUDA_GRAPH=0")
        fastllm_add_checked_test(cuda_nvfp4_sm120_tiles cuda_nvfp4_fused_test "PASS SM120 NVFP4 tiles" 600 sm120-tiles)
        fastllm_add_checked_test(cuda_nvfp4_swiglu_sm120 cuda_nvfp4_fused_test "PASS SM120 SwiGLU" 600 sm120-swiglu)
        set_tests_properties(cuda_nvfp4_sm120_tiles cuda_nvfp4_swiglu_sm120 PROPERTIES
            LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_q6_mmvq_test test/basic/test_cuda_q6_mmvq.cu)
        target_link_libraries(cuda_q6_mmvq_test PRIVATE fastllm)
        set_target_properties(cuda_q6_mmvq_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_q6_mmvq cuda_q6_mmvq_test "PASS Q6/Q5 multi-row" 600)
        set_tests_properties(cuda_q6_mmvq PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_causal_prefill_test test/basic/test_cuda_causal_prefill.cu)
        target_link_libraries(cuda_causal_prefill_test PRIVATE fastllm)
        set_target_properties(cuda_causal_prefill_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_causal_prefill cuda_causal_prefill_test "PASS causal prefill convolution" 600)
        set_tests_properties(cuda_causal_prefill PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_qwen4_sparse_prefill_test test/basic/test_cuda_qwen4_sparse_prefill.cu)
        target_link_libraries(cuda_qwen4_sparse_prefill_test PRIVATE fastllm)
        set_target_properties(cuda_qwen4_sparse_prefill_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_qwen4_sparse_prefill cuda_qwen4_sparse_prefill_test "PASS Qwen4 indexed sparse prefill and HyperMix" 600)
        set_tests_properties(cuda_qwen4_sparse_prefill PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_qwen4_qsa_requests_test test/basic/test_cuda_qwen4_qsa_requests.cu)
        target_include_directories(cuda_qwen4_qsa_requests_test PRIVATE include/devices/cuda)
        target_link_libraries(cuda_qwen4_qsa_requests_test PRIVATE fastllm)
        set_target_properties(cuda_qwen4_qsa_requests_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared)
        fastllm_add_checked_test(cuda_qwen4_qsa_requests cuda_qwen4_qsa_requests_test "PASS Qwen4 QSA graph requests" 180)
        set_tests_properties(cuda_qwen4_qsa_requests PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_qwen4_kvmem_test test/basic/test_cuda_qwen4_kvmem.cu)
        target_link_libraries(cuda_qwen4_kvmem_test PRIVATE fastllm)
        set_target_properties(cuda_qwen4_kvmem_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared)
        fastllm_add_checked_test(cuda_qwen4_kvmem cuda_qwen4_kvmem_test "PASS exact QSA host/device storage" 600)
        set_tests_properties(cuda_qwen4_kvmem PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        fastllm_add_checked_test(cuda_qwen4_causal_prefill cuda_qwen4_sparse_prefill_test
            "CAUSAL_SPLIT" 600 --causal-only)
        fastllm_add_checked_test(cuda_qwen4_causal_kvmem cuda_qwen4_kvmem_test
            "PASS causal split with host-tiered KV" 600 --causal-only)
        set_tests_properties(cuda_qwen4_causal_prefill cuda_qwen4_causal_kvmem PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        if(TARGET cuda_host_register_fault)
            fastllm_add_checked_test(cuda_qwen4_kvmem_pin_recovery cuda_qwen4_kvmem_test
                "PASS exact QSA host/device storage with split pinned backing" 180 --pin-recovery)
            set_tests_properties(cuda_qwen4_kvmem_pin_recovery PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 180
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=16777216")
            fastllm_add_checked_test(cuda_qwen4_kvmem_pin_failure cuda_qwen4_kvmem_test
                "PASS exact QSA host/device storage allocation failure cleanup" 60 --pin-failure)
            set_tests_properties(cuda_qwen4_kvmem_pin_failure PROPERTIES LABELS cuda RUN_SERIAL TRUE TIMEOUT 60
                ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_host_register_fault>;FASTLLM_TEST_PIN_MAX_BYTES=0")
        endif()

        add_executable(cuda_qwen4_confidence_test test/basic/test_cuda_qwen4_confidence.cu)
        target_link_libraries(cuda_qwen4_confidence_test PRIVATE fastllm)
        set_target_properties(cuda_qwen4_confidence_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_qwen4_confidence cuda_qwen4_confidence_test "PASS MTP confidence" 600)
        set_tests_properties(cuda_qwen4_confidence PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_t8_extended_test test/basic/test_cuda_gguf_t8_extended.cu)
        target_link_libraries(cuda_gguf_t8_extended_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_t8_extended_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_t8_extended cuda_gguf_t8_extended_test "PASS T8 extended projections" 600)
        set_tests_properties(cuda_gguf_t8_extended PROPERTIES LABELS cuda RUN_SERIAL TRUE)
        add_executable(cuda_gguf_t8_tiled_test test/basic/test_cuda_gguf_t8_tiled.cu)
        target_link_libraries(cuda_gguf_t8_tiled_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_t8_tiled_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_t8_tiled cuda_gguf_t8_tiled_test "PASS T8 tiled projections" 600)
        set_tests_properties(cuda_gguf_t8_tiled PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_t8_register_test test/basic/test_cuda_gguf_t8_register.cu)
        target_link_libraries(cuda_gguf_t8_register_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_t8_register_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_t8_register cuda_gguf_t8_register_test "PASS T8 register projections" 600)
        set_tests_properties(cuda_gguf_t8_register PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_expert_projection_test test/basic/test_cuda_gguf_expert_projection.cu)
        target_link_libraries(cuda_gguf_expert_projection_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_expert_projection_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_expert_projection cuda_gguf_expert_projection_test "PASS GGUF expert projection" 120)
        set_tests_properties(cuda_gguf_expert_projection PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_embedding_test test/basic/test_cuda_gguf_embedding.cu)
        target_link_libraries(cuda_gguf_embedding_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_embedding_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_embedding cuda_gguf_embedding_test "PASS GGUF embedding repeat" 600)
        set_tests_properties(cuda_gguf_embedding PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_decode_fusions_test test/basic/test_cuda_gguf_decode_fusions.cu)
        target_link_libraries(cuda_gguf_decode_fusions_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_decode_fusions_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_decode_fusions cuda_gguf_decode_fusions_test "PASS GGUF decode fusions" 600)
        set_tests_properties(cuda_gguf_decode_fusions PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_planar_t8_test
            test/basic/test_cuda_gguf_planar_t8.cu
            src/devices/cuda/fastllm-gguf-planar-t8.cu)
        target_link_libraries(cuda_gguf_planar_t8_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_planar_t8_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_planar_t8 cuda_gguf_planar_t8_test "PASS planar T8 cases=" 600)
        set_tests_properties(cuda_gguf_planar_t8 PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_planar_test test/basic/test_cuda_gguf_planar.cu)
        target_link_libraries(cuda_gguf_planar_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_planar_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_planar cuda_gguf_planar_test "PASS planar general cases=" 600)
        set_tests_properties(cuda_gguf_planar PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_gguf_linear_add_test test/basic/test_cuda_gguf_linear_add.cu)
        target_link_libraries(cuda_gguf_linear_add_test PRIVATE fastllm)
        set_target_properties(cuda_gguf_linear_add_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        fastllm_add_checked_test(cuda_gguf_linear_add cuda_gguf_linear_add_test "PASS GGUF LinearAdd" 600)
        set_tests_properties(cuda_gguf_linear_add PROPERTIES LABELS cuda RUN_SERIAL TRUE)

        add_executable(cuda_fp8_linear_add_test test/basic/test_cuda_fp8_linear_add.cu)
        target_link_libraries(cuda_fp8_linear_add_test PRIVATE fastllm)
        set_target_properties(cuda_fp8_linear_add_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_fp8_linear_add COMMAND cuda_fp8_linear_add_test)
        set_tests_properties(cuda_fp8_linear_add PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_executable(cuda_gdn_input_conv_test test/basic/test_cuda_gdn_input_conv.cu)
        target_link_libraries(cuda_gdn_input_conv_test PRIVATE fastllm)
        set_target_properties(cuda_gdn_input_conv_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_gdn_input_conv COMMAND cuda_gdn_input_conv_test)
        set_tests_properties(cuda_gdn_input_conv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(cuda_quantized_kv_graph_test test/basic/test_cuda_quantized_kv_graph.cu)
        target_link_libraries(cuda_quantized_kv_graph_test PRIVATE fastllm)
        set_target_properties(cuda_quantized_kv_graph_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_quantized_kv_graph COMMAND cuda_quantized_kv_graph_test)
        set_tests_properties(cuda_quantized_kv_graph PROPERTIES
            LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(cuda_fp4_kv_test test/basic/test_cuda_fp4_kv.cu)
        target_link_libraries(cuda_fp4_kv_test PRIVATE fastllm)
        set_target_properties(cuda_fp4_kv_test PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME cuda_fp4_kv COMMAND cuda_fp4_kv_test)
        set_tests_properties(cuda_fp4_kv PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
        add_test(NAME cuda_fp4_kv_native COMMAND cuda_fp4_kv_test)
        set_tests_properties(cuda_fp4_kv_native PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            ENVIRONMENT "FASTLLM_FORCE_NATIVE_ATTN=1")
        add_test(NAME cuda_fp4_kv_native_no_gqa COMMAND cuda_fp4_kv_test)
        set_tests_properties(cuda_fp4_kv_native_no_gqa PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            ENVIRONMENT "FASTLLM_FORCE_NATIVE_ATTN=1;FASTLLM_PAGED_GQA_DECODE=0")
        add_test(NAME cuda_fp4_kv_native_no_split COMMAND cuda_fp4_kv_test)
        set_tests_properties(cuda_fp4_kv_native_no_split PROPERTIES LABELS cuda SKIP_RETURN_CODE 77
            ENVIRONMENT "FASTLLM_FORCE_NATIVE_ATTN=1;FASTLLM_PAGED_NO_SPLIT=1")

        set(cuda_op_tests cudaInklingRelativeAttention cudaAttnResRegression cudaRoutedNvfp4Sm120)
        if (FASTLLM_INKLING_GROUPED_SM75)
            list(APPEND cuda_op_tests cudaGroupedMxfp8Sm75)
        endif()
        if (FASTLLM_GROUPED_SM120_SOURCES)
            list(APPEND cuda_op_tests cudaGroupedMxfp8Sm120 cudaGroupedBlockFp8Sm120)
        endif()
        foreach(op_test IN LISTS cuda_op_tests)
            add_executable(${op_test} test/ops/${op_test}.cu)
            target_link_libraries(${op_test} PRIVATE fastllm)
            add_test(NAME ${op_test} COMMAND ${op_test})
            set_tests_properties(${op_test} PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endforeach()

        add_executable(cudaGraphPoolMissRegression test/ops/cudaGraphPoolMissRegression.cpp)
        target_link_libraries(cudaGraphPoolMissRegression fastllm)
        target_include_directories(cudaGraphPoolMissRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME cudaGraphPoolMiss COMMAND cudaGraphPoolMissRegression)
        set_tests_properties(cudaGraphPoolMiss PROPERTIES LABELS cuda
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

        add_executable(marlinGraphScratchRegression test/ops/marlinGraphScratchRegression.cpp)
        target_link_libraries(marlinGraphScratchRegression fastllm)
        target_include_directories(marlinGraphScratchRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        foreach(marlin_dtype IN ITEMS nvfp4 fp8)
            add_test(NAME marlin_graph_scratch_${marlin_dtype}
                     COMMAND marlinGraphScratchRegression ${marlin_dtype})
            set_tests_properties(marlin_graph_scratch_${marlin_dtype} PROPERTIES
                LABELS cuda TIMEOUT 60 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endforeach()

        add_executable(cuda_nvfp4_graph_and_topk_test test/cuda/test_nvfp4_graph_and_topk.cpp)
        target_link_libraries(cuda_nvfp4_graph_and_topk_test PRIVATE fastllm)
        target_include_directories(cuda_nvfp4_graph_and_topk_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        fastllm_add_checked_test(cuda_nvfp4_graph_and_topk cuda_nvfp4_graph_and_topk_test "ALL REGRESSION CHECKS PASSED" 180)
        set_tests_properties(cuda_nvfp4_graph_and_topk PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(customAllReduceRegression test/ops/customAllReduceRegression.cpp)
        target_link_libraries(customAllReduceRegression fastllm)
        target_include_directories(customAllReduceRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

        if (UNIX)
            if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0)
                add_executable(customAllReduceNormRegression test/ops/customAllReduceNormRegression.cu)
                target_link_libraries(customAllReduceNormRegression PRIVATE fastllm)
                foreach(norm_ranks IN ITEMS 2 4 6 8)
                    add_test(NAME custom_all_reduce_norm_${norm_ranks}
                             COMMAND customAllReduceNormRegression ${norm_ranks})
                    set_tests_properties(custom_all_reduce_norm_${norm_ranks} PROPERTIES
                        LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
                    add_test(NAME custom_all_gather_norm_${norm_ranks}
                             COMMAND customAllReduceNormRegression ${norm_ranks} gather)
                    set_tests_properties(custom_all_gather_norm_${norm_ranks} PROPERTIES
                        LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
                endforeach()
            endif()
            add_executable(customAllGatherRegression test/ops/customAllGatherRegression.cu)
            target_link_libraries(customAllGatherRegression PRIVATE fastllm)
            foreach(gather_ranks IN ITEMS 2 4 6 8)
                add_test(NAME custom_all_gather_${gather_ranks}
                         COMMAND customAllGatherRegression ${gather_ranks})
                set_tests_properties(custom_all_gather_${gather_ranks} PROPERTIES
                    LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
                add_test(NAME custom_all_reduce_gather_${gather_ranks}
                         COMMAND customAllGatherRegression ${gather_ranks} joint)
                set_tests_properties(custom_all_reduce_gather_${gather_ranks} PROPERTIES
                    LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            endforeach()

            add_executable(customArRegistrationRegression test/ops/customArRegistrationRegression.cu)
            target_link_libraries(customArRegistrationRegression PRIVATE fastllm_tools)
            add_test(NAME custom_ar_registration COMMAND customArRegistrationRegression)
            add_test(NAME custom_ar_registration_pool_reuse COMMAND customArRegistrationRegression reuse)
            add_test(NAME custom_ar_selftest_upload COMMAND customArRegistrationRegression selftest)
            add_test(NAME custom_ar_transient_inputs COMMAND customArRegistrationRegression transient)
            set_tests_properties(custom_ar_registration custom_ar_registration_pool_reuse custom_ar_selftest_upload custom_ar_transient_inputs PROPERTIES
                LABELS cuda TIMEOUT 30 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endif()

        add_executable(fp8TpRepackDeadlockRegression test/ops/fp8TpRepackDeadlockRegression.cpp)
        target_link_libraries(fp8TpRepackDeadlockRegression fastllm)
        target_include_directories(fp8TpRepackDeadlockRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

        add_executable(nvfp4TpSplitRegression test/ops/nvfp4TpSplitRegression.cpp)
        target_link_libraries(nvfp4TpSplitRegression fastllm)
        target_include_directories(nvfp4TpSplitRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME nvfp4TpSplit COMMAND nvfp4TpSplitRegression)
        set_tests_properties(nvfp4TpSplit PROPERTIES LABELS cuda TIMEOUT 60 SKIP_RETURN_CODE 77)

        add_executable(qwen4QSASelectRegression test/ops/qwen4QSASelectRegression.cpp)
        target_link_libraries(qwen4QSASelectRegression fastllm)
        target_include_directories(qwen4QSASelectRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME qwen4QSASelect COMMAND qwen4QSASelectRegression)
        set_tests_properties(qwen4QSASelect PROPERTIES LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77)

        add_executable(qwen4TpSamplingRegression test/ops/qwen4TpSamplingRegression.cpp)
        target_link_libraries(qwen4TpSamplingRegression fastllm)
        target_include_directories(qwen4TpSamplingRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME qwen4TpSampling COMMAND qwen4TpSamplingRegression)
        set_tests_properties(qwen4TpSampling PROPERTIES LABELS cuda TIMEOUT 60 SKIP_RETURN_CODE 77)

        add_executable(qwen4TpMtpCollectiveRegression test/ops/qwen4TpMtpCollectiveRegression.cpp)
        target_link_libraries(qwen4TpMtpCollectiveRegression fastllm)
        target_include_directories(qwen4TpMtpCollectiveRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME qwen4TpMtpCollective COMMAND qwen4TpMtpCollectiveRegression)
        set_tests_properties(qwen4TpMtpCollective PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(moe16Regression test/ops/moe16Regression.cpp)
        target_link_libraries(moe16Regression fastllm)
        target_include_directories(moe16Regression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME moe16_bf16 COMMAND moe16Regression)
        add_test(NAME moe16_fp16 COMMAND moe16Regression fp16)
        set_tests_properties(moe16_bf16 moe16_fp16 PROPERTIES
            LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        foreach(component Sampling Gdn Experts Graph Parallel)
            set(target clover${component}Regression)
            string(TOLOWER ${component} component_lower)
            add_executable(${target} test/ops/${target}.cpp)
            target_link_libraries(${target} fastllm)
            target_include_directories(${target} PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME clover_${component_lower} COMMAND ${target})
            set_tests_properties(clover_${component_lower} PROPERTIES
                LABELS cuda TIMEOUT 120 SKIP_RETURN_CODE 77)
            if (NOT component STREQUAL "Sampling")
                add_test(NAME clover_${component_lower}_fp16 COMMAND ${target} fp16)
                set_tests_properties(clover_${component_lower}_fp16 PROPERTIES
                    LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            endif()
        endforeach()
        set_tests_properties(clover_graph clover_parallel PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
        set_tests_properties(clover_parallel clover_parallel_fp16 PROPERTIES LABELS "cuda;multigpu")
        add_test(NAME clover_p2p_allreduce COMMAND cloverParallelRegression allreduce)
        set_tests_properties(clover_p2p_allreduce PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_test(NAME clover_p2p_abort COMMAND cloverParallelRegression abort)
        set_tests_properties(clover_p2p_abort PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 15 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        add_test(NAME clover_parallel_rank_error COMMAND cloverParallelRegression rank-error)
        add_test(NAME clover_parallel_tp8 COMMAND cloverParallelRegression bf16 8)
        set_tests_properties(clover_parallel_rank_error clover_parallel_tp8 PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        if (USE_NUMAS)
            add_executable(hybridBF16Regression test/ops/hybridBF16Regression.cpp)
            target_link_libraries(hybridBF16Regression fastllm)
            target_include_directories(hybridBF16Regression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            add_test(NAME hybrid_bf16 COMMAND hybridBF16Regression)
            add_test(NAME hybrid_bf16_cache COMMAND hybridBF16Regression 67108864)
            set_tests_properties(hybrid_bf16 hybrid_bf16_cache PROPERTIES LABELS "cuda;numa" TIMEOUT 180 SKIP_RETURN_CODE 77)
        endif()

        add_executable(bf16MoeRegression test/ops/bf16MoeRegression.cpp)
        target_link_libraries(bf16MoeRegression fastllm)
        target_include_directories(bf16MoeRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME bf16Moe COMMAND bf16MoeRegression)
        set_tests_properties(bf16Moe PROPERTIES LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77)

        add_executable(qwen4HyperMixRegression test/ops/qwen4HyperMixRegression.cpp)
        target_link_libraries(qwen4HyperMixRegression fastllm)
        target_include_directories(qwen4HyperMixRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME qwen4HyperMix COMMAND qwen4HyperMixRegression)
        set_tests_properties(qwen4HyperMix PROPERTIES LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77)

        set_tests_properties(deepseek_v41_ops PROPERTIES LABELS cuda)

        add_executable(ncclOddTpRegression test/ops/ncclOddTpRegression.cu)
        add_executable(parallelRuntimeRegression test/ops/parallelRuntimeRegression.cu)
        add_executable(deepseekV41AttentionParallelRegression test/ops/deepseekV41AttentionParallelRegression.cpp)
        target_link_libraries(deepseekV41AttentionParallelRegression fastllm)
        target_include_directories(deepseekV41AttentionParallelRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if(UNIX)
            if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
                # Model-backed check. Pass the checkpoint containing mtp.safetensors.
                add_executable(inkling2DsparkRegression test/basic/test_inkling_dspark.cpp test/basic/inkling_dspark_test_hooks.cu)
                target_include_directories(inkling2DsparkRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
                target_link_libraries(inkling2DsparkRegression PRIVATE fastllm_tools fastkv ${FASTLLM_TEST_CUDART} ${CMAKE_DL_LIBS})
                set_target_properties(inkling2DsparkRegression PROPERTIES ENABLE_EXPORTS ON)
            endif()
            # Requires the TP fixture and eight otherwise idle GPUs; arguments
            # select DP topology, KV dtype, batch size and admission layout.
            add_executable(deepseekV41DsparkBatchRegression test/basic/test_deepseek_v41_dspark_batch.cpp)
            target_link_libraries(deepseekV41DsparkBatchRegression PRIVATE fastllm_tools fastkv ${CMAKE_DL_LIBS})
            target_include_directories(deepseekV41DsparkBatchRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        endif()
        target_link_libraries(parallelRuntimeRegression fastllm)
        add_test(NAME parallelRuntime COMMAND parallelRuntimeRegression)
        set_tests_properties(parallelRuntime PROPERTIES LABELS "cuda;multigpu" TIMEOUT 240 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        target_link_libraries(ncclOddTpRegression fastllm)
        target_include_directories(ncclOddTpRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME ncclOddTp COMMAND ncclOddTpRegression)
        set_tests_properties(ncclOddTp PROPERTIES LABELS cuda TIMEOUT 180 SKIP_RETURN_CODE 77)
        add_executable(ncclGatherScatterRegression test/ops/ncclGatherScatterRegression.cu)
        target_link_libraries(ncclGatherScatterRegression fastllm)
        target_include_directories(ncclGatherScatterRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME ncclGatherScatter COMMAND ncclGatherScatterRegression)
        add_test(NAME ncclGatherFailure COMMAND ncclGatherScatterRegression gather-failure)
        add_test(NAME ncclScatterFailure COMMAND ncclGatherScatterRegression scatter-failure)
        set_tests_properties(ncclGatherScatter ncclGatherFailure ncclScatterFailure PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(ncclPrefillSubmitRegression test/ops/ncclPrefillSubmitRegression.cu)
        target_link_libraries(ncclPrefillSubmitRegression PRIVATE fastllm cublas)
        target_include_directories(ncclPrefillSubmitRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_test(NAME ncclPrefillSubmit COMMAND ncclPrefillSubmitRegression)
        set_tests_properties(ncclPrefillSubmit PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 60 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            add_executable(ncclInitRegression test/ops/ncclInitRegression.cpp)
            target_link_libraries(ncclInitRegression PRIVATE fastllm ${CMAKE_DL_LIBS})
            target_include_directories(ncclInitRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
            # Export executable interposers for calls made from CUDA/NCCL DSOs.
            set_target_properties(ncclInitRegression PROPERTIES
                ENABLE_EXPORTS ON CUDA_RUNTIME_LIBRARY Shared)
            foreach(nccl_init_case IN ITEMS normal nan inf wrong_value init_error allocation_error
                    launch_error partial_launch_error
                    group_start group_end async_error init_hang group_hang stream_hang abort_hang)
                add_test(NAME nccl_init_${nccl_init_case} COMMAND ncclInitRegression ${nccl_init_case})
                set_tests_properties(nccl_init_${nccl_init_case} PROPERTIES
                    LABELS "cuda;multigpu" TIMEOUT 20 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
            endforeach()
        endif()
        add_executable(tp2WHT6AllReduceRegression test/ops/tp2WHT6AllReduceRegression.cu)
        target_include_directories(tp2WHT6AllReduceRegression PRIVATE include)
        target_link_libraries(tp2WHT6AllReduceRegression PRIVATE nccl Threads::Threads)
        add_test(NAME tp2WHT6AllReduce COMMAND tp2WHT6AllReduceRegression)
        set_tests_properties(tp2WHT6AllReduce PROPERTIES
            LABELS "cuda;multigpu" TIMEOUT 60 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

        add_executable(tp2MlpOverlapRegression test/ops/tp2MlpOverlapRegression.cu)
        target_include_directories(tp2MlpOverlapRegression PRIVATE include)
        target_link_libraries(tp2MlpOverlapRegression PRIVATE cublas nccl Threads::Threads)
        foreach(tp2_backend IN ITEMS nccl wht6)
            add_test(NAME tp2_mlp_overlap_${tp2_backend} COMMAND tp2MlpOverlapRegression ${tp2_backend})
            set_tests_properties(tp2_mlp_overlap_${tp2_backend} PROPERTIES
                LABELS "cuda;multigpu" TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endforeach()
    endif()
endif()

add_executable(webui example/webui/webui.cpp)
target_link_libraries(webui fastllm)
add_custom_command(
        TARGET webui
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory web
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/example/webui/web ${CMAKE_BINARY_DIR}/web
)

add_executable(benchmark example/benchmark/benchmark.cpp)
target_link_libraries(benchmark fastllm)

add_executable(apiserver example/apiserver/apiserver.cpp)
target_link_libraries(apiserver fastllm)

if (BUILD_CLI)
    add_executable(FastllmStudio_cli example/FastllmStudio/cli/cli.cpp example/FastllmStudio/cli/ui.cpp)
    target_link_libraries(FastllmStudio_cli fastllm)
endif()

add_library(fastllm_tools SHARED tools/src/pytools.cpp)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(fastllm_tools PRIVATE fastipc/fastipc.cpp)
endif()
target_link_libraries(fastllm_tools PRIVATE fastllm)
if (FASTLLM_DIAGNOSTIC_SYMBOLS AND NOT MSVC)
    target_compile_options(fastllm_tools PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-g1>)
endif()

# Python serving changes must reach the packaged tools directory even when the
# native fastllm_tools shared library is already up to date.  Keep the
# P-State controller and its server integration as explicit build outputs.
set(FASTLLM_PSTATE_PYTOOLS_DIR "${CMAKE_BINARY_DIR}/tools/ftllm")
set(FASTLLM_PSTATE_PYTOOLS_OUTPUTS
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/llm.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/server.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/pstate_controller.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/request_progress.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/request_diagnostics.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/terminal_colorizer.py"
    "${FASTLLM_PSTATE_PYTOOLS_DIR}/openai_server/fastllm_completion.py")
add_custom_command(
    OUTPUT ${FASTLLM_PSTATE_PYTOOLS_OUTPUTS}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${FASTLLM_PSTATE_PYTOOLS_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${FASTLLM_PSTATE_PYTOOLS_DIR}/openai_server"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/llm.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/llm.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/server.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/server.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/pstate_controller.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/pstate_controller.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/request_diagnostics.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/request_diagnostics.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/request_progress.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/request_progress.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/terminal_colorizer.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/terminal_colorizer.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/openai_server/fastllm_completion.py"
            "${FASTLLM_PSTATE_PYTOOLS_DIR}/openai_server/fastllm_completion.py"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/llm.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/server.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/pstate_controller.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/request_progress.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/request_diagnostics.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/terminal_colorizer.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/openai_server/fastllm_completion.py")
add_custom_target(fastllm_pstate_pytools_copy
    DEPENDS ${FASTLLM_PSTATE_PYTOOLS_OUTPUTS})
add_dependencies(fastllm_tools fastllm_pstate_pytools_copy)

if(FASTLLM_MERGE_MEDIA)
    # ctypes entry points have no static callers. Retain all model objects and
    # their embedded device images, including the architecture-specific kernels.
    set(media_components fastllm_continuous fastllm_nomas fastllm_minimax_h3
        fastllm_qwen_image fastllm_lingbot fastllm_duo)
    target_link_libraries(fastllm_tools PRIVATE "-Wl,--whole-archive")
    foreach(component IN LISTS media_components)
        target_link_libraries(fastllm_tools PRIVATE "$<TARGET_FILE:${component}>")
    endforeach()
    target_link_libraries(fastllm_tools PRIVATE "-Wl,--no-whole-archive")
    add_dependencies(fastllm_tools ${media_components})
    target_include_directories(fastllm_tools INTERFACE "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_SOURCE_DIR}/third_party/json11" "${PROJECT_SOURCE_DIR}/third_party/flashinfer")
    set_target_properties(fastllm_tools PROPERTIES INSTALL_RPATH
        "$ORIGIN;$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cublas/lib;$ORIGIN/../nvidia/nccl/lib")
endif()

set(BUILD_INFO_MERGED_MEDIA "false")
if (NOT BUILD_INFO_PACKED_EP_CUBINS)
    set(BUILD_INFO_PACKED_EP_CUBINS false)
endif()
if(FASTLLM_MERGE_MEDIA)
    set(BUILD_INFO_MERGED_MEDIA "true")
endif()
set(BUILD_INFO_USE_CUDA "false")
set(BUILD_INFO_USE_ROCM "false")
set(BUILD_INFO_USE_NUMAS "false")
set(BUILD_INFO_USE_TFACC "false")
set(BUILD_INFO_USE_TOPS "false")
set(BUILD_INFO_USE_IVCOREX "false")
if (USE_CUDA)
    set(BUILD_INFO_USE_CUDA "true")
endif()
if (USE_ROCM)
    set(BUILD_INFO_USE_ROCM "true")
endif()
if (USE_NUMAS)
    set(BUILD_INFO_USE_NUMAS "true")
endif()
if (USE_TFACC)
    set(BUILD_INFO_USE_TFACC "true")
endif()
if (USE_TOPS)
    set(BUILD_INFO_USE_TOPS "true")
endif()
if (USE_IVCOREX)
    set(BUILD_INFO_USE_IVCOREX "true")
endif()
# Provenance is recorded at configure time; runtime does not invoke Git.
execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE FASTLLM_BUILD_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if (NOT FASTLLM_BUILD_COMMIT)
    set(FASTLLM_BUILD_COMMIT "unknown")
endif()
string(TIMESTAMP FASTLLM_BUILD_CONFIGURED_UTC "%Y-%m-%dT%H:%M:%SZ" UTC)
file(WRITE ${CMAKE_BINARY_DIR}/build_info.json
"{\n  \"source_commit\": \"${FASTLLM_BUILD_COMMIT}\",\n  \"configured_utc\": \"${FASTLLM_BUILD_CONFIGURED_UTC}\",\n  \"cuda_architectures\": \"${CMAKE_CUDA_ARCHITECTURES}\",\n  \"USE_CUDA\": ${BUILD_INFO_USE_CUDA},\n  \"USE_ROCM\": ${BUILD_INFO_USE_ROCM},\n  \"USE_NUMAS\": ${BUILD_INFO_USE_NUMAS},\n  \"USE_TFACC\": ${BUILD_INFO_USE_TFACC},\n  \"USE_TOPS\": ${BUILD_INFO_USE_TOPS},\n  \"USE_IVCOREX\": ${BUILD_INFO_USE_IVCOREX},\n  \"packed_ep_cubins\": ${BUILD_INFO_PACKED_EP_CUBINS},\n  \"merged_media\": ${BUILD_INFO_MERGED_MEDIA}\n}\n")

# copy_directory overlays existing files. Replace each shipped EP package so
# incremental builds cannot bundle CUBINs retired from its manifest.
file(GLOB sm120_ep_manifests "${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools/kernels/mxfp4_ep/*/manifest.json")
foreach(manifest IN LISTS sm120_ep_manifests)
    get_filename_component(package_dir "${manifest}" DIRECTORY)
    get_filename_component(package_name "${package_dir}" NAME)
    add_custom_command(TARGET fastllm_tools POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E remove_directory "${CMAKE_BINARY_DIR}/tools/ftllm/kernels/mxfp4_ep/${package_name}"
        VERBATIM)
endforeach()

if (${CMAKE_HOST_WIN32})
    add_custom_command(
            TARGET fastllm_tools
            POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory tools
            COMMAND ${CMAKE_COMMAND} -E make_directory tools/ftllm
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools ${CMAKE_BINARY_DIR}/tools/ftllm/.
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_triton_server.py ${CMAKE_BINARY_DIR}/tools/ftllm/fastllm_triton_server.py
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/tools/scripts ${CMAKE_BINARY_DIR}/tools/.
            COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_BINARY_DIR}/$(Configuration)/fastllm_tools.dll ${CMAKE_BINARY_DIR}/tools/ftllm/.
            COMMAND ${CMAKE_COMMAND} -E remove ${CMAKE_BINARY_DIR}/$(Configuration)/fastllm_tools.dll
            COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_BINARY_DIR}/build_info.json ${CMAKE_BINARY_DIR}/tools/ftllm/.
    )
else()
    # Keep the linker output at its packaged location so dependent targets
    # track a stable artifact. The generator expression also keeps that path
    # unchanged for multi-config generators.
    set_target_properties(fastllm_tools PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/tools/ftllm>")
    add_custom_command(
            TARGET fastllm_tools
            POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory tools
            COMMAND ${CMAKE_COMMAND} -E make_directory tools/ftllm
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_pytools ${CMAKE_BINARY_DIR}/tools/ftllm/.
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/tools/fastllm_triton_server.py ${CMAKE_BINARY_DIR}/tools/ftllm/fastllm_triton_server.py
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/tools/scripts ${CMAKE_BINARY_DIR}/tools/.
            COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_BINARY_DIR}/build_info.json ${CMAKE_BINARY_DIR}/tools/ftllm/.
    )
endif()

if (FASTLLM_MIMO_EP8_MEGA_ENABLED AND ("100" IN_LIST FASTLLM_MIMO_MEGA_ARCHS OR "103" IN_LIST FASTLLM_MIMO_MEGA_ARCHS))
    add_custom_command(TARGET fastllm_tools POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/deep_gemm_blackwell
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/LICENSE
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm_blackwell/UPSTREAM.json
            ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/deep_gemm_blackwell)
endif()

foreach(asset IN ITEMS demo.html openapi.json)
    configure_file("tools/qwen_image/${asset}" "${CMAKE_BINARY_DIR}/tools/ftllm/qwen_image_assets/${asset}" COPYONLY)
endforeach()
foreach(asset IN ITEMS demo.html server.py convert_assets.py)
    configure_file("tools/lingbot_world/${asset}" "${CMAKE_BINARY_DIR}/tools/ftllm/lingbot_world_assets/${asset}" COPYONLY)
endforeach()

foreach(duo_asset IN ITEMS live.html avc-player.js presets/default.txt
                           presets/default-256x192.bf16 presets/default-512x384.bf16)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/tools/duo/${duo_asset}"
                   "${CMAKE_BINARY_DIR}/tools/ftllm/duo_assets/${duo_asset}" COPYONLY)
endforeach()

# Distribute attribution for projections and optional low-latency backends.
if (USE_CUDA AND NOT USE_ROCM)
    foreach(dep naivert_projection naivert_dsa naivert_draft naivert_flex)
        file(GLOB attribution_files
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/${dep}/LICENSE*"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/${dep}/NOTICE*"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/${dep}/UPSTREAM.json")
        add_custom_command(TARGET fastllm_tools POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/${dep}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${attribution_files}
                ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/${dep})
    endforeach()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/naivert_flex/THIRD_PARTY_NOTICES.upstream.md"
        "${CMAKE_BINARY_DIR}/tools/ftllm/licenses/naivert_flex/THIRD_PARTY_NOTICES.md" COPYONLY)
endif()

if (USE_CUDA AND NOT USE_ROCM)
    # A package-only update must refresh the POST_BUILD copy as well.
    set_property(TARGET fastllm_tools APPEND PROPERTY LINK_DEPENDS
        ${sm120_ep_manifests} "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_sm120_ep/UPSTREAM.json")
    add_custom_command(TARGET fastllm_tools POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/flashinfer_sm120_ep
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_sm120_ep
            ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/flashinfer_sm120_ep)
endif()

if (USE_CUDA AND NOT USE_ROCM AND NOT CUDA_NO_TENSOR_CORE)
    add_custom_command(TARGET fastllm_tools POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/maya_exl3
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/maya_exl3/LICENSE
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/maya_exl3/LICENSE.exllamav3
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/maya_exl3/NOTICE.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/maya_exl3/UPSTREAM.json
            ${CMAKE_BINARY_DIR}/tools/ftllm/licenses/maya_exl3)
endif()


endif()

if(BUILD_NATIVE_SERVER)
    if(BUILD_TESTING OR UNIT_TEST)
        enable_testing()
    endif()
    add_subdirectory(server)
endif()
