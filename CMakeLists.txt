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

# Pass USDT probe arguments in registers or as constants, never as memory
# operands (sys/sdt.h defaults to "nor"). Where an argument lands otherwise
# depends on register allocation, so unrelated code changes move it; on
# arm64 GCC then emits bare stack slots such as 8@[sp], which bpftrace reads
# wrongly.
add_compile_definitions(STAP_SDT_ARG_CONSTRAINT=nr)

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

# Build identity (src/version.cpp): version, git sha and dirty flag, read
# from git on every build by cmake/version.cmake. Builds without .git
# (Docker) pass them in; the Dockerfile has matching ARGs.
set(PARCAGPU_VERSION "" CACHE STRING "Version (default: git describe)")
set(PARCAGPU_GIT_SHA "" CACHE STRING "Git sha (default: git rev-parse HEAD)")
set(PARCAGPU_GIT_DIRTY "" CACHE STRING
    "1 if built from a modified tree, 0 if not (default: from git)")
add_custom_target(parcagpu_version
    COMMAND ${CMAKE_COMMAND}
        -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        -DOUTPUT=${GENERATED_DIR}/parcagpu_version.h
        -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
        "-DCUDA_INCLUDE_DIR=${CUDA_INCLUDE_DIR}"
        -DPARCAGPU_VERSION=${PARCAGPU_VERSION}
        -DPARCAGPU_GIT_SHA=${PARCAGPU_GIT_SHA}
        -DPARCAGPU_GIT_DIRTY=${PARCAGPU_GIT_DIRTY}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake
    BYPRODUCTS ${GENERATED_DIR}/parcagpu_version.h
    COMMENT "Checking parcagpu version"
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
    src/graph_launches.cpp
    src/kernel_activity.cpp
    src/kernel_stats.cpp
    src/log.cpp
    src/nvtx_collector.cpp
    src/nvtx_injection.cpp
    src/thread_exit_wait.cpp
    src/version.cpp
    ${PROTON_SOURCES}
)

# Wire USDT probe artifacts into the build
add_custom_target(probes_generated
    DEPENDS ${GENERATED_DIR}/probes.h
            ${CMAKE_CURRENT_BINARY_DIR}/probes.o
)
add_dependencies(parcagpucupti probes_generated parcagpu_version)
target_link_libraries(parcagpucupti ${CMAKE_CURRENT_BINARY_DIR}/probes.o)

# Link against system libraries only (NOT libcupti - loaded dynamically by Proton)
target_link_libraries(parcagpucupti
    dl
    pthread
)
# Bind every import at load time. A lazy PLT binding made from a CUPTI or
# driver callback can take the dynamic loader's lock (glibc add_dependency),
# which deadlocks against a thread inside dlopen that calls into CUDA.
target_link_options(parcagpucupti PRIVATE -Wl,-z,now)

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

    # LD_PRELOAD shim counting loader-lock calls from callbacks
    # (test-loader-lock.sh).
    add_library(loader_lock_guard SHARED
        test/loader_lock_guard.c
    )
    target_link_libraries(loader_lock_guard dl)
    set_target_properties(loader_lock_guard PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )

    # Forks after initialization and exits the child (fork-exit test).
    add_executable(test_fork_exit
        test/test_fork_exit.c
    )
    target_link_libraries(test_fork_exit
        dl
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_fork_exit PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Exits while a callback is running (exit-callbacks test).
    add_executable(test_exit_callbacks
        test/test_exit_callbacks.c
    )
    target_include_directories(test_exit_callbacks PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    target_link_libraries(test_exit_callbacks
        dl
        pthread
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_exit_callbacks PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Exits with PC sampling enabled on a context (exit-pc-sampling test).
    add_executable(test_exit_pc_sampling
        test/test_exit_pc_sampling.c
    )
    target_include_directories(test_exit_pc_sampling PRIVATE
        ${CUDA_INCLUDE_DIR}
    )
    target_link_libraries(test_exit_pc_sampling
        dl
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_exit_pc_sampling PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Mock CUPTI under versioned names only, with matching sonames, in a
    # directory of their own (versioned-cupti test).
    foreach(major 12 13)
        add_library(cupti_mock_${major} SHARED
            test/mock_cupti.c
        )
        target_include_directories(cupti_mock_${major} PRIVATE
            ${CUDA_INCLUDE_DIR}
        )
        target_link_options(cupti_mock_${major} PRIVATE
            -Wl,-soname,libcupti.so.${major}
        )
        set_target_properties(cupti_mock_${major} PROPERTIES
            PREFIX ""
            OUTPUT_NAME "libcupti"
            SUFFIX ".so.${major}"
            NO_SONAME ON
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/versioned-cupti"
        )
    endforeach()

    # Loads libparcagpucupti.so as the driver does (versioned-cupti test).
    # Links only the mock driver: CUPTI must come from the test's library path.
    add_executable(test_versioned_cupti
        test/test_versioned_cupti.c
    )
    target_link_libraries(test_versioned_cupti dl)
    set_target_properties(test_versioned_cupti PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Another CUPTI client subscribing after parcagpu (disable test).
    add_executable(test_disable
        test/test_disable.c
    )
    target_link_libraries(test_disable
        dl
        -Wl,--no-as-needed
        cuda_mock
        cupti_mock
        -Wl,--as-needed
    )
    set_target_properties(test_disable PROPERTIES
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

    add_executable(test_correlation_filter_expiry
        test/test_correlation_filter_expiry.cpp
        src/correlation_filter.cpp
    )
    target_include_directories(test_correlation_filter_expiry PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(test_correlation_filter_expiry PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_graph_map_expiry
        test/test_graph_map_expiry.cpp
        src/correlation_filter.cpp
    )
    target_include_directories(test_graph_map_expiry PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(test_graph_map_expiry PROPERTIES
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

    # Links log.cpp alone, with the USDT probe object it fires.
    add_executable(test_log_stderr
        test/test_log_stderr.cpp
        src/log.cpp
        src/version.cpp
    )
    add_dependencies(test_log_stderr probes_generated parcagpu_version)
    target_include_directories(test_log_stderr PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_log_stderr
        ${CMAKE_CURRENT_BINARY_DIR}/probes.o
        pthread
    )
    set_target_properties(test_log_stderr PROPERTIES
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
        pthread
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

    # PC sampling gate unit test, always under ThreadSanitizer.
    add_executable(test_gate
        test/test_gate.cpp
        src/pc_gate.cpp
    )
    target_include_directories(test_gate PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(test_gate PRIVATE -fsanitize=thread -O1 -g)
    target_link_options(test_gate PRIVATE -fsanitize=thread)
    target_link_libraries(test_gate pthread)
    set_target_properties(test_gate PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Kernel activity switch unit test, always under ThreadSanitizer.
    add_executable(test_kernel_activity
        test/test_kernel_activity.cpp
        src/kernel_activity.cpp
    )
    target_include_directories(test_kernel_activity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(test_kernel_activity PRIVATE -fsanitize=thread -O1 -g)
    target_link_options(test_kernel_activity PRIVATE -fsanitize=thread)
    target_link_libraries(test_kernel_activity pthread)
    set_target_properties(test_kernel_activity PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Graph launch staleness and kernel_stats scale unit test: CUPTI's graph
    # timing simulated on a fake clock.
    add_executable(test_graph_launches
        test/test_graph_launches.cpp
        src/graph_launches.cpp
        src/kernel_activity.cpp
    )
    target_include_directories(test_graph_launches PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_graph_launches pthread)
    set_target_properties(test_graph_launches PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Attach cycle unit test: detach and attach timing and the launches
    # estimated while detached, on a fake clock.
    add_executable(test_attach_cycle
        test/test_attach_cycle.cpp
        src/kernel_activity.cpp
    )
    target_include_directories(test_attach_cycle PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_attach_cycle pthread)
    set_target_properties(test_attach_cycle PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # ---- CTest registration ------------------------------------------------
    #
    # Labels select what runs where:
    #   unit  single-process checks, no GPU or root
    #   mock  drives libparcagpucupti.so against mock CUDA/CUPTI, no GPU or root
    #   root  attaches bpftrace or the BPF activity parser; the script re-execs
    #         itself under sudo
    #   gpu   needs a real NVIDIA GPU (also labeled root)
    #
    # Run with `make test` (unit+mock), `make test-root`, `make test-gpu`, or a
    # single test with `make test-<name>`.
    enable_testing()

    set(PARCAGPU_TEST_BIN ${CMAKE_BINARY_DIR}/bin)
    set(PARCAGPU_TEST_LIB ${CMAKE_BINARY_DIR}/lib/libparcagpucupti.so)
    set(PARCAGPU_BPF_PARSER ${CMAKE_CURRENT_SOURCE_DIR}/test/bpf/activity_parser)

    # parcagpu_test(<name> LABELS ... [TIMEOUT s] [ENV k=v ...]
    #               [REQUIRES file ...] COMMAND ...)
    function(parcagpu_test name)
        cmake_parse_arguments(T "" "TIMEOUT" "LABELS;ENV;REQUIRES;COMMAND" ${ARGN})
        if(NOT T_TIMEOUT)
            set(T_TIMEOUT 120)
        endif()
        add_test(NAME ${name} COMMAND ${T_COMMAND}
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(${name} PROPERTIES
            LABELS "${T_LABELS}"
            TIMEOUT ${T_TIMEOUT}
            ENVIRONMENT "TEST_BUILD_DIR=${CMAKE_BINARY_DIR};LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/lib;${T_ENV}"
        )
        if(T_REQUIRES)
            set_tests_properties(${name} PROPERTIES REQUIRED_FILES "${T_REQUIRES}")
        endif()
        # BPF tests attach to live processes and write fixed /tmp logs; keep
        # them away from each other and from the timing-sensitive mock tests.
        if("root" IN_LIST T_LABELS)
            set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE)
        endif()
    endfunction()

    # unit
    parcagpu_test(machine-gpus LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_machine_gpus)
    parcagpu_test(profiling-access LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_profiling_access)
    parcagpu_test(callback-name LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_callback_name)
    parcagpu_test(correlation-filter-expiry LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_correlation_filter_expiry)
    parcagpu_test(graph-map-expiry LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_graph_map_expiry)
    parcagpu_test(log-stderr LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_log_stderr)
    parcagpu_test(nvtx LABELS unit
        ENV PARCAGPU_TEST_LIB=${PARCAGPU_TEST_LIB}
        COMMAND ${PARCAGPU_TEST_BIN}/test_nvtx)
    # setarch -R: TSan can't map its shadow memory with recent kernels' ASLR
    # entropy.
    parcagpu_test(gate LABELS unit
        COMMAND setarch -R ${PARCAGPU_TEST_BIN}/test_gate)
    parcagpu_test(kernel-activity LABELS unit
        COMMAND setarch -R ${PARCAGPU_TEST_BIN}/test_kernel_activity)
    parcagpu_test(graph-launches LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_graph_launches)
    parcagpu_test(attach-cycle LABELS unit
        COMMAND ${PARCAGPU_TEST_BIN}/test_attach_cycle)

    # mock
    parcagpu_test(cupti-prof LABELS mock
        COMMAND ${PARCAGPU_TEST_BIN}/test_cupti_prof ${PARCAGPU_TEST_LIB} --duration=5)
    parcagpu_test(graph-rate-limit LABELS mock
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-graph-rate-limit.sh)
    parcagpu_test(pc-contexts LABELS mock
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-pc-contexts.sh)
    parcagpu_test(loader-lock LABELS mock
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-loader-lock.sh)
    parcagpu_test(fork-exit LABELS mock TIMEOUT 30
        COMMAND ${PARCAGPU_TEST_BIN}/test_fork_exit ${PARCAGPU_TEST_LIB})
    parcagpu_test(disable LABELS mock TIMEOUT 30
        COMMAND ${PARCAGPU_TEST_BIN}/test_disable ${PARCAGPU_TEST_LIB})
    parcagpu_test(cubin-reload LABELS mock
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-cubin-reload.sh)
    parcagpu_test(exit-callbacks LABELS mock TIMEOUT 30
        COMMAND ${PARCAGPU_TEST_BIN}/test_exit_callbacks ${PARCAGPU_TEST_LIB})
    parcagpu_test(exit-pc-sampling LABELS mock TIMEOUT 30
        COMMAND ${PARCAGPU_TEST_BIN}/test_exit_pc_sampling ${PARCAGPU_TEST_LIB})
    parcagpu_test(exit-pc-sampling-busy LABELS mock TIMEOUT 30
        COMMAND ${PARCAGPU_TEST_BIN}/test_exit_pc_sampling ${PARCAGPU_TEST_LIB}
            --busy)
    parcagpu_test(attach-cycle-mock LABELS mock TIMEOUT 60
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-attach-cycle.sh)
    parcagpu_test(versioned-cupti LABELS mock TIMEOUT 60
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-versioned-cupti.sh)
    find_program(GO_EXECUTABLE go)
    if(GO_EXECUTABLE)
        add_test(NAME agent-ctl COMMAND ${GO_EXECUTABLE} test -count=1 ./...
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/test/agentctl)
        set_tests_properties(agent-ctl PROPERTIES
            LABELS mock
            TIMEOUT 300
            ENVIRONMENT "TEST_BUILD_DIR=${CMAKE_BINARY_DIR}"
        )
    else()
        message(STATUS "go not found: agent-ctl test not registered")
    endif()

    # root (bpftrace / BPF activity parser, mock CUPTI)
    parcagpu_test(blocking-mock LABELS root
        REQUIRES ${CMAKE_CURRENT_SOURCE_DIR}/test/agentctl/testagent
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-blocking-mock.sh)
    parcagpu_test(log LABELS root
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-log.sh)
    parcagpu_test(pc-mock LABELS root
        REQUIRES ${PARCAGPU_BPF_PARSER}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-pc-mock.sh)
    parcagpu_test(flush-count LABELS root
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-flush-count.sh)
    parcagpu_test(nvtx-real LABELS root
        REQUIRES ${PARCAGPU_BPF_PARSER}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-nvtx-real.sh)

    # gpu
    parcagpu_test(pc-real LABELS gpu root
        REQUIRES ${PARCAGPU_BPF_PARSER}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/test-pc-real.sh)
    parcagpu_test(graph-repro-real LABELS gpu root
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test/graph-repro-real.sh)
endif()
