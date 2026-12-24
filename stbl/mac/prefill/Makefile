# stbl/mac/prefill: the prompt path's kernels. `make test` runs the correctness tests (synthetic data at the model's
# shapes; the real-weight test when its shard is complete), `make bench` the timings at real shapes.
CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -ffp-contract=off -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I. -Ibuild
# -U: the engine library's Metal table (pf_kernels.mm's weak stbl_mac_metal_sources) is absent from the test programs
LDFLAGS := -framework Metal -framework Foundation -pthread -Wl,-U,_stbl_mac_metal_sources
T := ../../../tests/mac/prefill
SRC := pf_kernels.mm pf_plan.cpp
HDR := pf_kernels.h pf_ctx.h pf_plan.h build/prefill.metal.inc

.PHONY: all test bench real clean api
all: build/test_prefill build/bench_prefill build/test_real api

build/prefill.metal.inc: prefill.metal
	@mkdir -p build
	{ printf 'R"PFMETAL('; cat prefill.metal; printf ')PFMETAL"\n'; } > $@

# core's safetensors reader (the shared copy, or the branch's stbl/mac/core once merged)
CORE ?= $(firstword $(wildcard ../core/safetensors.h) $(wildcard $(HOME)/src/external/mac-dsv41-shared/core/safetensors.h))
CORE_DIR := $(dir $(CORE))

build/test_prefill build/bench_prefill: build/%: $(T)/%.mm $(SRC) $(HDR) $(T)/pf_ref.h
	$(CXX) $(CXXFLAGS) -I$(T) $< $(SRC) $(LDFLAGS) -o $@

build/test_real: $(T)/test_real.mm $(SRC) $(HDR) $(T)/pf_ref.h
ifeq ($(CORE),)
	@printf '#!/bin/sh\necho "test_real: skipped (no core safetensors reader)"\n' > $@ && chmod +x $@
else
	$(CXX) $(CXXFLAGS) -I$(T) -I$(CORE_DIR) $< $(SRC) $(CORE_DIR)safetensors.cpp $(LDFLAGS) -o $@
endif

# the engine-facing entry points compile against this tree's engine headers (stbl/mac, as the library build includes them)
api: build/prefill_api.o
build/prefill_api.o: prefill.mm prefill.h pf_kernels.h pf_ctx.h build/prefill.metal.inc
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++20 -I.. -I../.. -c prefill.mm -o $@

test: build/test_prefill build/test_real api
	./build/test_prefill
	./build/test_real

bench: build/bench_prefill
	./build/bench_prefill

clean:
	rm -rf build
