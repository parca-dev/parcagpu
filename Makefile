.PHONY: all clean test lint build-amd64 build-arm64 build-all cross docker-push docker-test-build docker-test-run format local debug generate bpf-test microbenchmarks test-multi test-pc-real test-pc-mock test-blocking-mock test-graph-rate-limit test-pc-contexts test-nvtx test-nvtx-real test-agent-ctl test-gate test-machine-gpus test-profiling-access test-callback-name test-log

LIB_NAME = libparcagpucupti.so
# Bundled CUPTI that Docker builds ship next to $(LIB_NAME)
BUNDLED_CUPTI = libcupti.so.12 libcupti.so.13 libnvperf_host.so.12 libnvperf_host.so.13

# Version for parcagpu's startup log record; Docker builds have no .git.
PARCAGPU_VERSION ?= $(shell git describe --always --dirty --tags 2>/dev/null || echo unknown)

# Default target: build for both architectures
all: build-all

# Build libparcagpucupti.so for AMD64 using Docker
build-amd64:
	@echo "=== Building $(LIB_NAME) for AMD64 with Docker ==="
	@mkdir -p /tmp/parcagpu-build-amd64
	@docker buildx create --name parcagpu-builder --use --bootstrap 2>/dev/null || docker buildx use parcagpu-builder
	@docker buildx build -f Dockerfile \
		--build-arg PARCAGPU_VERSION=$(PARCAGPU_VERSION) \
		--target export \
		--output type=local,dest=/tmp/parcagpu-build-amd64 \
		--platform linux/amd64 .
	@mkdir -p build/amd64
	@cd /tmp/parcagpu-build-amd64 && cp $(LIB_NAME) $(BUNDLED_CUPTI) $(CURDIR)/build/amd64/
	@echo "AMD64 library built: build/amd64/$(LIB_NAME) (with bundled CUPTI 12 and 13)"

# Build libparcagpucupti.so for ARM64 using Docker
build-arm64:
	@echo "=== Building $(LIB_NAME) for ARM64 with Docker ==="
	@mkdir -p /tmp/parcagpu-build-arm64
	@docker buildx create --name parcagpu-builder --use --bootstrap 2>/dev/null || docker buildx use parcagpu-builder
	@docker buildx build -f Dockerfile \
		--build-arg PARCAGPU_VERSION=$(PARCAGPU_VERSION) \
		--target export \
		--output type=local,dest=/tmp/parcagpu-build-arm64 \
		--platform linux/arm64 .
	@mkdir -p build/arm64
	@cd /tmp/parcagpu-build-arm64 && cp $(LIB_NAME) $(BUNDLED_CUPTI) $(CURDIR)/build/arm64/
	@echo "ARM64 library built: build/arm64/$(LIB_NAME) (with bundled CUPTI 12 and 13)"

# Build both architectures
build-all: build-amd64 build-arm64
	@echo "=== All artifacts built ==="
	@echo "AMD64: build/amd64/$(LIB_NAME)"
	@echo "ARM64: build/arm64/$(LIB_NAME)"

# Build runtime container image for both architectures
# Multi-platform images stay in buildx cache. Use docker-push to push to registry.
cross:
	@echo "=== Building runtime container for AMD64 and ARM64 ==="
	@docker buildx create --name parcagpu-builder --use --bootstrap 2>/dev/null || docker buildx use parcagpu-builder
	@docker buildx build -f Dockerfile \
		--build-arg PARCAGPU_VERSION=$(PARCAGPU_VERSION) \
		--target runtime \
		--platform linux/amd64,linux/arm64 \
		.
	@echo "Runtime container built for both platforms (cached, not loaded into Docker)"

# Local build with CMake (for development/testing) - default is Release with symbols
local:
	@echo "=== Building locally with CMake (RelWithDebInfo) ==="
	@cmake -B build-local -S . -DCMAKE_BUILD_TYPE=RelWithDebInfo
	@cmake --build build-local
	@echo "Local build complete: build-local/lib/$(LIB_NAME)"

# Debug build with CMake (full debug, no optimizations)
debug:
	@echo "=== Building debug version with CMake ==="
	@cmake -B build-local -S . -DCMAKE_BUILD_TYPE=Debug
	@cmake --build build-local
	@echo "Debug build complete: build-local/lib/$(LIB_NAME)"

# Run local tests
test: local
	@echo "=== Running tests ==="
	@LD_LIBRARY_PATH="$(CURDIR)/build-local/lib:$$LD_LIBRARY_PATH" \
		./build-local/bin/test_cupti_prof build-local/lib/libparcagpucupti.so --duration=5

# NVTX collector unit test (mock CUPTI, no GPU, no root)
# Machine GPU count and the default launch rate limit split (no GPU/root).
test-machine-gpus: local
	./build-local/bin/test_machine_gpus

# Driver profiling restriction and CAP_SYS_ADMIN check (no GPU/root).
test-profiling-access: local
	./build-local/bin/test_profiling_access

# Name reported for API callbacks: symbolName only for kernel launches (no GPU/root).
test-callback-name: local
	./build-local/bin/test_callback_name

test-nvtx: local
	@echo "=== Running NVTX test ==="
	@LD_LIBRARY_PATH="$(CURDIR)/build-local/lib:$$LD_LIBRARY_PATH" \
		PARCAGPU_TEST_LIB=build-local/lib/libparcagpucupti.so \
		./build-local/bin/test_nvtx

# PC sampling gate unit test (no GPU), under ThreadSanitizer. setarch -R:
# TSAN can't map its shadow memory with recent kernels' ASLR entropy.
test-gate:
	@echo "=== Running gate test ==="
	@mkdir -p build-local/bin
	@$(CXX) -std=c++17 -O1 -g -fsanitize=thread -Isrc \
		-I$(or $(CUDA_INCLUDE_DIR),/usr/local/cuda/include) \
		src/pc_gate.cpp test/test_gate.cpp -o build-local/bin/test_gate -lpthread
	@setarch -R ./build-local/bin/test_gate

# Clean build artifacts
clean:
	@echo "=== Cleaning build artifacts ==="
	@rm -rf build build-local bin lib
	@rm -rf CMakeCache.txt CMakeFiles/ cmake_install.cmake compile_commands.json
	@echo "Clean complete"

# Build and push multi-arch Docker images to ghcr.io
# Set IMAGE_TAG to override the default tag (e.g., make docker-push IMAGE_TAG=v1.0.0)
# Set IMAGE to override the image name (e.g., make docker-push IMAGE=ghcr.io/myuser/parcagpu)
IMAGE ?= ghcr.io/parca-dev/parcagpu
IMAGE_TAG ?= latest
docker-push:
	@echo "=== Setting up buildx builder ==="
	@docker buildx create --name parcagpu-builder --use --bootstrap 2>/dev/null || docker buildx use parcagpu-builder
	@echo "=== Building and pushing multi-arch Docker images to $(IMAGE):$(IMAGE_TAG) ==="
	@docker buildx build -f Dockerfile \
		--build-arg PARCAGPU_VERSION=$(PARCAGPU_VERSION) \
		--target runtime \
		--platform linux/amd64,linux/arm64 \
		--tag $(IMAGE):$(IMAGE_TAG) \
		--push \
		.
	@echo "Images pushed successfully to $(IMAGE):$(IMAGE_TAG)"

# Build test container image
docker-test-build: build-amd64
	@echo "=== Building test container image ==="
	@docker build -f Dockerfile.test -t parcagpu-test:latest .
	@echo "Test container built: parcagpu-test:latest"

# Run tests in container
# Pass arguments with ARGS variable (e.g., make docker-test-run ARGS="--forever")
docker-test-run: docker-test-build
	@echo "=== Running tests in container ==="
	@docker run --rm parcagpu-test:latest $(ARGS)

# Build microbenchmark CUDA toys (with DWARF debug info for cubin symbolization)
NVCC ?= nvcc
CUDA_ARCH ?= native
MICROBENCH_SRCS := $(wildcard microbenchmarks/*.cu)
MICROBENCH_BINS := $(MICROBENCH_SRCS:.cu=)

microbenchmarks: $(MICROBENCH_BINS)

microbenchmarks/%: microbenchmarks/%.cu
	$(NVCC) -g -lineinfo -arch=$(CUDA_ARCH) -o $@ $<

# Run go generate for the BPF test program (compiles .bpf.c via bpf2go)
# Requires: clang, libbpf-dev, bpftool (for vmlinux.h), Go 1.21+
generate:
	@echo "=== Generating BPF objects ==="
	@if [ ! -f test/bpf/vmlinux.h ]; then \
		echo "Generating vmlinux.h from kernel BTF..."; \
		bpftool btf dump file /sys/kernel/btf/vmlinux format c > test/bpf/vmlinux.h; \
	fi
	@cd test/bpf && \
		USDT_HEADERS=$$(go list -m -f '{{.Dir}}' github.com/parca-dev/usdt)/ebpf && \
		export USDT_HEADERS && \
		go generate ./...

# Build the BPF activity parser test program
bpf-test: generate
	@echo "=== Building BPF activity parser test ==="
	@cd test/bpf && CGO_ENABLED=0 go build -o activity_parser .
	@echo "BPF test built: test/bpf/activity_parser"

# Run test_cupti_prof and BPF activity parser in parallel.
# The BPF test attaches to the activity_batch USDT probe and logs kernel activities.
# Requires root (sudo) for BPF.
test-multi: local bpf-test
	@echo "=== Running test with BPF activity parser ==="
	@LIB_PATH="build-local/lib/libparcagpucupti.so"; \
	export LD_LIBRARY_PATH="$(CURDIR)/build-local/lib:$$LD_LIBRARY_PATH"; \
	./build-local/bin/test_cupti_prof "$${LIB_PATH}" --kernel-names=kernel_names.txt --duration=10 & \
	TEST_PID=$$!; \
	sleep 1; \
	echo "test_cupti_prof PID: $${TEST_PID}"; \
	echo "Starting BPF activity parser (requires root)..."; \
	sudo test/bpf/activity_parser -pid $${TEST_PID} -lib "$$(pwd)/$${LIB_PATH}" -v & \
	BPF_PID=$$!; \
	wait $${TEST_PID}; \
	TEST_EXIT=$$?; \
	sleep 1; \
	sudo kill $${BPF_PID} 2>/dev/null; wait $${BPF_PID} 2>/dev/null; \
	echo "=== test-multi completed (test exit: $${TEST_EXIT}) ==="

# Run pc_sample_toy with BPF activity parser and verify stall reason map is received.
# Requires: real GPU, root (sudo) for BPF, pc_sample_toy compiled separately.
test-pc-real: local bpf-test microbenchmarks
	sudo -E test/test-pc-real.sh

# Real NVTX clients (nvtx3 C headers; Python nvtx package if NVTX_PYTHON is
# set) loading parcagpu via NVTX_INJECTION64_PATH, consumed by the BPF
# parser. No GPU; requires root (sudo) for BPF.
test-nvtx-real: local bpf-test
	sudo -E test/test-nvtx-real.sh

# Mock PC sampling test — no GPU required, uses mock CUPTI/CUDA. Also covers
# graph launches (guards driver cuGraphLaunch CBID subscription).
test-pc-mock: local bpf-test
	sudo -E test/test-pc-mock.sh

# cuda_blocking_call probe test (mock CUPTI, bpftrace, no GPU)
test-blocking-mock: local
	sudo -E test/test-blocking-mock.sh

# Log channel: replay to a late consumer, error on a failed start, level
# (mock CUPTI, bpftrace, no GPU)
test-log: local
	sudo -E test/test-log.sh

# Drives test_cupti_prof at a production TRT-LLM 4-GPU peak (graph rate-limit stress). No GPU.
test-graph-rate-limit: local
	test/test-graph-rate-limit.sh

# Agent control over procctl, driven by a Go procctl agent against mock CUPTI.
# No GPU/root.
test-agent-ctl: local
	cd test/agentctl && go test -count=1 -v ./...

# PC sampling start/stop bookkeeping across several mock contexts. No GPU/root.
test-pc-contexts: local
	test/test-pc-contexts.sh

# Stock LLVM clang-format style (.clang-format). Covers every tracked C, C++
# and CUDA source; the proton submodule and generated files are not tracked
# here, so they are excluded automatically.
CLANG_FORMAT ?= clang-format
FORMAT_FILES = $(shell git ls-files '*.c' '*.cc' '*.cpp' '*.h' '*.hpp' '*.cu' '*.cuh')

format:
	@echo "=== Formatting source files ($$($(CLANG_FORMAT) --version)) ==="
	@$(CLANG_FORMAT) -i -style=file $(FORMAT_FILES)

# Fails if any file is not clang-format clean; prints the offending lines.
lint:
	@$(CLANG_FORMAT) --dry-run --Werror -style=file $(FORMAT_FILES)
	@echo "clang-format: clean"
