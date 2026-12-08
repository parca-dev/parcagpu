.PHONY: all clean test test-agent lint build-amd64 build-arm64 build-all cross docker-push docker-test-build docker-test-run format local debug generate bpf-test microbenchmarks test-multi test-root test-gpu test-list

LIB_NAME = libparcagpucupti.so
# Bundled CUPTI that Docker builds ship next to $(LIB_NAME)
BUNDLED_CUPTI = libcupti.so.12 libcupti.so.13 libnvperf_host.so.12 libnvperf_host.so.13

# Build identity (src/version.h). Docker builds have no .git, so it is
# worked out here and passed in.
PARCAGPU_VERSION ?= $(shell git describe --always --dirty --tags 2>/dev/null)
PARCAGPU_GIT_SHA ?= $(shell git rev-parse HEAD 2>/dev/null)
PARCAGPU_GIT_DIRTY ?= $(if $(PARCAGPU_VERSION),$(if $(filter %-dirty,$(PARCAGPU_VERSION)),1,0))
VERSION_ARGS = --build-arg PARCAGPU_VERSION=$(PARCAGPU_VERSION) \
	--build-arg PARCAGPU_GIT_SHA=$(PARCAGPU_GIT_SHA) \
	--build-arg PARCAGPU_GIT_DIRTY=$(PARCAGPU_GIT_DIRTY)

# Default target: build for both architectures
all: build-all

# Build libparcagpucupti.so for AMD64 using Docker
build-amd64:
	@echo "=== Building $(LIB_NAME) for AMD64 with Docker ==="
	@mkdir -p /tmp/parcagpu-build-amd64
	@docker buildx create --name parcagpu-builder --use --bootstrap 2>/dev/null || docker buildx use parcagpu-builder
	@docker buildx build -f Dockerfile \
		$(VERSION_ARGS) \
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
		$(VERSION_ARGS) \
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
		$(VERSION_ARGS) \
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

# ---- Tests ----------------------------------------------------------------
# Tests are registered with CTest in CMakeLists.txt, each labeled unit, mock,
# root or gpu. `make test-list` shows them; `make test-<name>` runs one.
# Extra ctest flags go in CTEST_ARGS, e.g. CTEST_ARGS="-j4 --repeat until-fail:5".
CTEST = ctest --test-dir build-local --output-on-failure $(CTEST_ARGS)

# unit + mock: no GPU, no root.
test: local
	@$(CTEST) -LE 'root|gpu'

# bpftrace / BPF activity parser tests against mock CUPTI. No GPU; the scripts
# re-exec themselves under sudo.
test-root: local bpf-test test-agent
	@$(CTEST) -L root -LE gpu

# Real-GPU tests (also need root).
test-gpu: local bpf-test microbenchmarks
	@$(CTEST) -L gpu

test-list: local
	@ctest --test-dir build-local -N --print-labels
	@ctest --test-dir build-local -N

# One test by CTest name: make test-nvtx, make test-pc-mock, ...
test-%: local
	@$(CTEST) -R '^$*$$'

test-pc-mock test-nvtx-real test-pc-real: bpf-test
test-blocking-mock: test-agent
test-pc-real: microbenchmarks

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
		$(VERSION_ARGS) \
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
# Any bpftool build can dump vmlinux.h; set BPFTOOL when the one on PATH is a
# wrapper with no binary for the running kernel (e.g. CI runners).
BPFTOOL ?= bpftool
generate:
	@echo "=== Generating BPF objects ==="
	@if [ ! -f test/bpf/vmlinux.h ]; then \
		echo "Generating vmlinux.h from kernel BTF..."; \
		$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > test/bpf/vmlinux.h.tmp && \
		mv test/bpf/vmlinux.h.tmp test/bpf/vmlinux.h; \
	fi
	@cd test/bpf && \
		go mod download github.com/parca-dev/usdt && \
		USDT_HEADERS=$$(go list -m -f '{{.Dir}}' github.com/parca-dev/usdt)/ebpf && \
		export USDT_HEADERS && \
		go generate ./...

# Build the BPF activity parser test program
# Stand-in agent for shell tests that need a feature bit (test-blocking-mock).
test-agent:
	@cd test/agentctl && CGO_ENABLED=0 go build -o testagent ./cmd/testagent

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
