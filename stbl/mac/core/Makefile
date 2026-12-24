# stbl/mac/core: the Metal context, the safetensors reader, the format decoders.
#   make            build libstblmaccore.a, inspect, and the tests
#   make test       run the tests (real-checkpoint checks run when STBL_MODEL_DIR or the default dir has shards)
#   make inspect-model   print the checkpoint's tensor classes (STBL_MODEL_DIR, default ~/models/DeepSeek-V4.1-Flash-1214)
CORE   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT   := $(abspath $(CORE)/../../..)
TESTS  := $(ROOT)/tests/mac/core
BUILD  := $(CORE)/build
CXX    := clang++
CXXFLAGS := -std=c++20 -O2 -g -Wall -Wextra -Wno-unused-parameter -I$(CORE) -DSTBL_MAC_CORE_SRC_DIR='"$(CORE)"'
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc
LDLIBS := -framework Metal -framework Foundation
STBL_MODEL_DIR ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214

LIB := $(BUILD)/libstblmaccore.a
OBJS := $(BUILD)/mac_ctx.o $(BUILD)/safetensors.o
TEST_BINS := $(BUILD)/test_formats $(BUILD)/test_ctx $(BUILD)/test_safetensors $(BUILD)/test_real

all: $(LIB) $(BUILD)/inspect $(TEST_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/mac_ctx.o: $(CORE)/mac_ctx.mm $(CORE)/mac_ctx.h | $(BUILD)
	$(CXX) $(OBJCFLAGS) -c $< -o $@
$(BUILD)/safetensors.o: $(CORE)/safetensors.cpp $(CORE)/safetensors.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(LIB): $(OBJS)
	rm -f $@ && ar rcs $@ $^

$(BUILD)/inspect: $(CORE)/inspect.cpp $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LIB) -o $@
$(BUILD)/test_formats: $(TESTS)/test_formats.mm $(CORE)/formats.metal.h $(LIB)
	$(CXX) $(OBJCFLAGS) $< $(LIB) $(LDLIBS) -o $@
$(BUILD)/test_ctx: $(TESTS)/test_ctx.mm $(LIB)
	$(CXX) $(OBJCFLAGS) $< $(LIB) $(LDLIBS) -o $@
$(BUILD)/test_real: $(TESTS)/test_real.mm $(LIB)
	$(CXX) $(OBJCFLAGS) $< $(LIB) $(LDLIBS) -o $@
$(BUILD)/test_safetensors: $(TESTS)/test_safetensors.cpp $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LIB) -o $@

test: all
	$(BUILD)/test_formats
	$(BUILD)/test_ctx
	STBL_MODEL_DIR=$(STBL_MODEL_DIR) $(BUILD)/test_safetensors
	STBL_MODEL_DIR=$(STBL_MODEL_DIR) $(BUILD)/test_real

inspect-model: $(BUILD)/inspect
	$(BUILD)/inspect $(STBL_MODEL_DIR)

clean:
	rm -rf $(BUILD)

.PHONY: all test clean inspect-model
