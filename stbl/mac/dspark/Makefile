# The DSpark drafter (stbl/mac/dspark): `make test` runs the protocol test (host only), the drafter against the FP64
# reference on synthetic weights at the real shapes, and on the real weights when their shards are complete; `make bench`
# times a draft. The kernels compile at load from dspark.metal (no offline Metal toolchain needed).
CXX ?= clang++
HERE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(HERE)/../../..)
TESTS := $(ROOT)/tests/mac/dspark
BUILD := $(HERE)build
CKPT ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214
CXXFLAGS := -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -I$(HERE) -I$(ROOT)/stbl/mac
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc -DDSPARK_METAL_SRC='"$(HERE)dspark.metal"' -DSTBL_MAC_CORE_SRC_DIR='"$(ROOT)/stbl/mac/core"'
LDFLAGS := -framework Metal -framework Foundation -pthread

# (linear's routed.mm sees the engine's types on this include path, so core's context links in too)
LIB_SRC := $(HERE)drafter.mm $(HERE)st_reader.cpp $(ROOT)/stbl/mac/linear/linear.mm $(ROOT)/stbl/mac/linear/routed.mm \
	$(ROOT)/stbl/mac/core/mac_ctx.mm $(ROOT)/stbl/mac/core/safetensors.cpp
LIB_HDR := $(HERE)drafter.h $(HERE)protocol.h $(HERE)formats.h $(HERE)st_reader.h

.PHONY: all test test-protocol test-drafter test-engine-api test-golden bench clean

# the engine's interface (dspark.h / dspark.mm) against the tree's core and engine types
CORE := $(ROOT)/stbl/mac/core
API_FLAGS := -O2 -std=c++20 -ffp-contract=off -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
	-I$(ROOT)/stbl/mac -DSTBL_MAC_CORE_SRC_DIR='"$(CORE)"' -DDSPARK_METAL_SRC='"$(HERE)dspark.metal"'
API_SRC := $(HERE)dspark.mm $(LIB_SRC)
HAVE_SHARED := $(wildcard $(ROOT)/stbl/mac/engine/types.h)

all: $(BUILD)/test_protocol $(BUILD)/test_drafter $(BUILD)/test_golden $(if $(HAVE_SHARED),$(BUILD)/test_engine_api)

GOLDEN ?= $(HOME)/mk-ref/dsv41-1214
$(BUILD)/test_golden: $(TESTS)/test_golden.mm $(TESTS)/npz.h $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_golden.mm $(LIB_SRC) $(LDFLAGS) -o $@

test-golden: $(BUILD)/test_golden
	$(BUILD)/test_golden $(CKPT) $(GOLDEN)
	DSPARK_TEST_SHARED_EMBED=1 $(BUILD)/test_golden $(CKPT) $(GOLDEN) | tail -6

$(BUILD)/test_engine_api: $(TESTS)/test_engine_api.mm $(API_SRC) $(LIB_HDR) $(HERE)dspark.h $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(API_FLAGS) $(TESTS)/test_engine_api.mm $(API_SRC) $(LDFLAGS) -o $@

test-engine-api: $(if $(HAVE_SHARED),$(BUILD)/test_engine_api)
	$(if $(HAVE_SHARED),$(BUILD)/test_engine_api $(CKPT),@echo "test_engine_api: SKIPPED (no $(SHARED)/engine/types.h)")

$(BUILD)/test_protocol: $(TESTS)/test_protocol.mm $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_protocol.mm $(LIB_SRC) $(LDFLAGS) -o $@

$(BUILD)/test_drafter: $(TESTS)/test_drafter.mm $(TESTS)/ref_dspark.cpp $(TESTS)/ref_dspark.h $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_drafter.mm $(TESTS)/ref_dspark.cpp $(LIB_SRC) $(LDFLAGS) -o $@

test-protocol: $(BUILD)/test_protocol
	$(BUILD)/test_protocol

test-drafter: $(BUILD)/test_drafter
	$(BUILD)/test_drafter --real $(CKPT) --bench 10

test: test-protocol test-engine-api test-golden test-drafter

bench: $(BUILD)/test_drafter
	$(BUILD)/test_drafter --skip-synthetic --real $(CKPT) --bench 50

clean:
	rm -rf $(BUILD)
