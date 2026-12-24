# stbl/mac/linear: the linear kernels (linear.h). make test | bench | lib
ROOT := ../../..
B := build
CXX ?= clang++
# the engine's and core's headers ("engine/types.h", "core/mac_ctx.h"): stbl/mac once they are merged, else the shared
# copies they publish
INC_ROOT ?= $(if $(wildcard ../engine/types.h),..,$(HOME)/src/external/mac-dsv41-shared)
CXXFLAGS := -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -fobjc-arc -I$(INC_ROOT) -I$(ROOT)/stbl -I.
REF_FLAGS := -ffp-contract=off
LIBS := -framework Metal -framework Foundation
T := $(ROOT)/tests/mac/linear
# core's safetensors reader: the branch's stbl/mac/core once merged, else the shared copy core publishes
CORE ?= $(if $(wildcard ../core/safetensors.cpp),../core,$(HOME)/src/external/mac-dsv41-shared/core)

all: lib $(B)/test_linear $(B)/bench_linear $(B)/test_real $(B)/test_routed $(B)/test_rowcount

lib: $(B)/liblinear.a

$(B)/linear_src.inc: linear.metal | $(B)
	{ printf 'R"LINSRC('; cat $<; printf ')LINSRC"\n'; } > $@

$(B)/linear.o: linear.mm linear.h $(B)/linear_src.inc | $(B)
	$(CXX) $(CXXFLAGS) -I$(B) -c $< -o $@

$(B)/routed.o: routed.mm linear.h | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(B)/mac_ctx.o: $(INC_ROOT)/core/mac_ctx.mm | $(B)
	$(CXX) -O2 -std=c++20 -fobjc-arc -I$(INC_ROOT)/core -I$(INC_ROOT) -c $< -o $@

$(B)/liblinear.a: $(B)/linear.o $(B)/routed.o
	ar rcs $@ $^

$(B)/test_linear: $(T)/test_linear.mm $(T)/ref.h $(T)/harness.h $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o
	$(CXX) $(CXXFLAGS) $(REF_FLAGS) $< $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o $(LIBS) -o $@

$(B)/bench_linear: $(T)/bench_linear.mm $(T)/harness.h $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o
	$(CXX) $(CXXFLAGS) $< $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o $(LIBS) -o $@

$(B)/test_wide: $(T)/test_wide.mm $(T)/harness.h $(B)/liblinear.a $(B)/mac_ctx.o
	$(CXX) $(CXXFLAGS) $(REF_FLAGS) $< $(B)/liblinear.a $(B)/mac_ctx.o $(LIBS) -o $@
$(B)/test_routed: $(T)/test_routed.mm $(T)/ref.h $(T)/harness.h $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o
	$(CXX) $(CXXFLAGS) $(REF_FLAGS) $< $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o $(LIBS) -o $@

$(B)/test_rowcount: $(T)/test_rowcount.mm $(T)/ref.h $(T)/harness.h $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o
	$(CXX) $(CXXFLAGS) $(REF_FLAGS) $< $(B)/liblinear.a $(B)/mac_ctx.o $(B)/safetensors.o $(LIBS) -o $@

$(B)/safetensors.o: $(CORE)/safetensors.cpp $(CORE)/safetensors.h | $(B)
	$(CXX) -O2 -std=c++17 -I$(CORE) -c $< -o $@

$(B)/test_real: $(T)/test_real.mm $(T)/ref.h $(T)/harness.h $(B)/liblinear.a $(B)/safetensors.o $(B)/mac_ctx.o
	$(CXX) -I$(CORE) $(CXXFLAGS) $(REF_FLAGS) $< $(B)/liblinear.a $(B)/safetensors.o $(B)/mac_ctx.o $(LIBS) -o $@

$(B):
	mkdir -p $@

test: $(B)/test_linear $(B)/test_routed $(B)/test_real $(B)/test_wide $(B)/test_rowcount
	$(B)/test_linear
	$(B)/test_wide
	$(B)/test_routed
	$(B)/test_rowcount
	$(B)/test_real

test-quick: $(B)/test_linear
	$(B)/test_linear quick

bench: $(B)/bench_linear
	$(B)/bench_linear

clean:
	rm -rf $(B)

.PHONY: all lib test test-quick bench clean
