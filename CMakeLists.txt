cmake_minimum_required(VERSION 3.18)
project(parcagpu LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Max records buffered per nvtx_event_batch probe fire. NVTX events are an
# order of magnitude rarer than PC samples, so 256 keeps wakeup overhead in
# the weeds without delaying ranges noticeably. Allowed: 128/256/512/1024.
set(PARCAGPU_NVTX_BATCH_SIZE 256 CACHE STRING
    "Max NVTX events per nvtx_event_batch probe (128/256/512/1024)")
add_compile_definitions(PARCAGPU_NVTX_BATCH_SIZE=${PARCAGPU_NVTX_BATCH_SIZE})

# Version reported in parcagpu's startup log record. Docker builds have no
# .git and pass it in (Dockerfile ARG PARCAGPU_VERSION).
if(NOT DEFINED PARCAGPU_VERSION)
    execute_process(
        COMMAND git describe --always --dirty --tags
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE PARCAGPU_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT PARCAGPU_VERSION)
        set(PARCAGPU_VERSION "unknown")
    endif()
endif()
message(STATUS "parcagpu version: ${PARCAGPU_VERSION}")
set_property(SOURCE src/log.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS PARCAGPU_VERSION="${PARCAGPU_VERSION}")

# Default to Release with debug symbols
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Compiler flags for different build types
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g -O0")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO} -g -O2")
set(CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO} -g -O2")

# Set proton directory (git submodule or Docker build)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/proton")
    set(PROTON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/proton")
elseif(EXISTS "/build/proton")
    set(PROTON_DIR "/build/proton")
else()
    message(FATAL_ERROR "Could not find proton directory. Expected at ${CMAKE_CURRENT_SOURCE_DIR}/proton or /build/proton")
endif()
message(STATUS "Using Proton from: ${PROTON_DIR}")

# Find CUDA headers (allow fallback to manual path for header-only builds)
if(NOT DEFINED CUDA_INCLUDE_DIR)
    # Prefer /usr/local/cuda over system-installed CUDA packages, which may
    # ship older headers (e.g. CUDA 12.0) missing symbols that Proton needs.
    if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS "/usr/local/cuda/include/cuda.h")
        set(CUDAToolkit_ROOT "/usr/local/cuda")
    endif()
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(CUDA_INCLUDE_DIR ${CUDAToolkit_INCLUDE_DIRS})
    else()
        # Fallback for header-only builds (e.g., Docker with ghcr.io/parca-dev/cuda-headers)
        set(CUDA_INCLUDE_DIR "/usr/local/cuda/include")
        if(NOT EXISTS "${CUDA_INCLUDE_DIR}/cuda.h")
            message(FATAL_ERROR "Could not find CUDA headers. Set CUDA_INCLUDE_DIR or install CUDA Toolkit.")
        endif()
        message(STATUS "Using CUDA headers from: ${CUDA_INCLUDE_DIR}")
    endif()
endif()

set(GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GENERATED_DIR})

# Include directories from proton
include_directories(
    ${PROTON_DIR}/csrc/include
    ${PROTON_DIR}/common/include
    ${CUDA_INCLUDE_DIR}
    ${GENERATED_DIR}
)

# Generate USDT probe header and object from probes.d
find_program(DTRACE dtrace REQUIRED)

add_custom_command(
    OUTPUT ${GENERATED_DIR}/probes.h
    COMMAND ${DTRACE} -h -s ${CMAKE_CURRENT_SOURCE_DIR}/src/probes.d
                         -o ${GENERATED_DIR}/probes.h
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probes.d
    COMMENT "Generating USDT probe header (probes.h)"
)

add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/probes.o
    COMMAND ${DTRACE} -G -s ${CMAKE_CURRENT_SOURCE_DIR}/src/probes.d
                         -o ${CMAKE_CURRENT_BINARY_DIR}/probes.o
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probes.d
    COMMENT "Generating USDT probe object (probes.o)"
)

# Collect proton driver source files we need
# Note: We only link driver APIs and callback utilities (no profiler dependencies)
set(PROTON_SOURCES
    ${PROTON_DIR}/csrc/lib/Driver/GPU/CuptiApi.cpp
    ${PROTON_DIR}/csrc/lib/Driver/GPU/CudaApi.cpp
    ${PROTON_DIR}/csrc/lib/Profiler/Cupti/CuptiCallbacks.cpp
)

# Build the shared library
add_library(parcagpucupti SHARED
    src/cupti.cpp
    src/agent_ctl.cpp
    src/pc_sampling.cpp
    src/pc_gate.cpp
    src/correlation_filter.cpp
    src/device_info.cpp
    src/env_config.cpp
    src/kernel_stats.cpp
    src/log.cpp
    src/nvtx_collector.cpp
    src/nvtx_injection.cpp
    ${PROTON_SOURCES}
)

# Wire USDT probe artifacts into the build
add_custom_target(probes_generated
    DEPENDS ${GENERATED_DIR}/probes.h
            ${CMAKE_CURRENT_BINARY_DIR}/probes.o
)
add_dependencies(parcagpucupti probes_generated)
target_link_libraries(parcagpucupti ${CMAKE_CURRENT_BINARY_DIR}/probes.o)

# Link against system libraries only (NOT libcupti - loaded dynamically by Proton)
target_link_libraries(parcagpucupti
    dl
    pthread
)

# Set output directory
set_target_properties(parcagpucupti PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    OUTPUT_NAME "parcagpucupti"
)

# Install target
install(TARGETS parcagpucupti
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/parcagpu
)

# Build test infrastructure
option(BUILD_TESTS "Build test infrastructure" ON)

if(BUILD_TESTS)
    # Mock CUDA library for testing (minimal - just cuDriverGetVersion)
    add_library(cuda_mock SHARED
        test/mock_cuda.c
    )
    target_include_directories(cuda_mock PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    set_target_properties(cuda_mock PROPERTIES
        OUTPUT_NAME "cuda"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )

    # Mock CUPTI library for testing
    add_library(cupti_mock SHARED
        test/mock_cupti.c
    )
    target_include_directories(cupti_mock PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    set_target_properties(cupti_mock PROPERTIES
        OUTPUT_NAME "cupti"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )

    # Test executable
    add_executable(test_cupti_prof
        test/test_cupti_prof.c
    )
    target_include_directories(test_cupti_prof PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    # Link against mock libraries so their symbols are globally visible.
    # This lets Proton's dlopen(RTLD_NOLOAD) find them, and lets the test
    # access __cupti_runtime_api_callback etc. via dlsym(RTLD_DEFAULT).
    # --no-as-needed forces the linker to keep them even though the test
    # only accesses their symbols via dlsym, not direct references.
    target_link_libraries(test_cupti_prof
        dl
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_cupti_prof PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Create libcuda.so.1 symlink for test (Proton expects libcuda.so.1)
    add_custom_command(TARGET cuda_mock POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink
            libcuda.so
            ${CMAKE_BINARY_DIR}/lib/libcuda.so.1
        COMMENT "Creating libcuda.so.1 symlink"
    )

    # Focused NVTX injection test. Acts as an NVTX client: calls
    # InitializeInjectionNvtx2 in libparcagpucupti.so, calls through the
    # installed handlers, and asserts via the collector's test-only accessors.
    add_executable(test_machine_gpus
        test/test_machine_gpus.cpp
    )
    target_include_directories(test_machine_gpus PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(test_machine_gpus PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_profiling_access
        test/test_profiling_access.cpp
    )
    target_include_directories(test_profiling_access PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(test_profiling_access PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_callback_name
        test/test_callback_name.cpp
        ${PROTON_SOURCES}
    )
    target_include_directories(test_callback_name PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_callback_name dl)
    set_target_properties(test_callback_name PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_nvtx
        test/test_nvtx.c
    )
    target_include_directories(test_nvtx PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    target_link_libraries(test_nvtx
        dl
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_nvtx PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Real header-only nvtx3 client for test-nvtx-real.sh. Finds parcagpu
    # only through NVTX_INJECTION64_PATH; no CUDA.
    add_executable(nvtx_client
        test/nvtx_client.c
    )
    target_include_directories(nvtx_client PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    target_link_libraries(nvtx_client
        dl
        pthread
    )
    set_target_properties(nvtx_client PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endif()
