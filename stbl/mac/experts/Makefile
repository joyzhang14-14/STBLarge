# The experts module: SSD expert stream and cache for DeepSeek-V4.1-Flash-1214 on Metal.
#   make test        layout, cache (synthetic + real shards when present, Metal), simulator; TSan run of the cache
#   make bench       the SSD benchmark binary (run it by hand, see ssd_bench.mm)
#   make sim         the route-trace simulator binary
#   make pack        the packer (pack_main.cpp): the packed, slot-shaped copy of the experts
#   make all         also cache_replay: the real cache on the real shards driven by a trace (see replay_main.mm)
# Build products go to stbl/build/ (git-ignored).
BUILD := ../../build/mac/experts
TESTS := ../../../tests/mac/experts

CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc
METAL := -framework Metal -framework Foundation

LIB_SRCS := layout.cpp cache.mm pack.cpp
HDRS := layout.h cache.h pack.h

# test_store builds against core and the engine's types: from the tree when they are there, else the shared copies.
SHARED ?= $(HOME)/src/external/mac-dsv41-shared
CORE_DIR := $(if $(wildcard ../core/mac_ctx.mm),$(abspath ../core),$(SHARED)/core)
ENGINE_INC := $(if $(wildcard ../engine/types.h),$(abspath ..),$(SHARED))
STORE_FLAGS := -std=c++20 -O2 -Wall -Wno-unused-parameter -fobjc-arc -I$(abspath ..) -I$(ENGINE_INC) \
	-I$(dir $(CORE_DIR)) -I$(CORE_DIR) -DSTBL_MAC_CORE_SRC_DIR='"$(CORE_DIR)"'

.PHONY: all test bench sim pack clean
all: $(BUILD)/test_layout $(BUILD)/test_cache $(BUILD)/test_sim $(BUILD)/ssd_bench $(BUILD)/expert_sim $(BUILD)/cache_replay $(BUILD)/pack

$(BUILD):
	@mkdir -p $@

$(BUILD)/test_layout: layout.cpp layout.h $(TESTS)/test_layout.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) layout.cpp $(TESTS)/test_layout.cpp -o $@

$(BUILD)/test_cache: $(LIB_SRCS) $(HDRS) sim.cpp sim.h $(TESTS)/test_cache.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) $(LIB_SRCS) sim.cpp $(TESTS)/test_cache.mm $(METAL) -o $@

$(BUILD)/test_cache_tsan: $(LIB_SRCS) $(HDRS) sim.cpp sim.h $(TESTS)/test_cache.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) -O1 -g -fsanitize=thread $(LIB_SRCS) sim.cpp $(TESTS)/test_cache.mm $(METAL) -o $@

$(BUILD)/test_sim: sim.cpp sim.h layout.h $(TESTS)/test_sim.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) sim.cpp $(TESTS)/test_sim.cpp -o $@

$(BUILD)/expert_sim: sim.cpp sim.h layout.h sim_main.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) sim.cpp sim_main.cpp -o $@

$(BUILD)/test_store: $(LIB_SRCS) $(HDRS) store.mm experts.h $(TESTS)/test_store.mm Makefile | $(BUILD)
	$(CXX) $(STORE_FLAGS) $(LIB_SRCS) store.mm $(CORE_DIR)/mac_ctx.mm $(CORE_DIR)/safetensors.cpp \
		$(TESTS)/test_store.mm $(METAL) -o $@

$(BUILD)/cache_replay: $(LIB_SRCS) $(HDRS) sim.cpp sim.h replay_main.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) $(LIB_SRCS) sim.cpp replay_main.mm $(METAL) -o $@

$(BUILD)/pack: layout.cpp pack.cpp layout.h pack.h cache.h pack_main.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) layout.cpp pack.cpp pack_main.cpp -o $@

$(BUILD)/test_pack: $(LIB_SRCS) $(HDRS) $(TESTS)/test_pack.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) $(LIB_SRCS) $(TESTS)/test_pack.mm $(METAL) -o $@

$(BUILD)/ssd_bench: ssd_bench.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) ssd_bench.mm $(METAL) -o $@

test: $(BUILD)/test_layout $(BUILD)/test_cache $(BUILD)/test_cache_tsan $(BUILD)/test_sim $(BUILD)/test_pack $(BUILD)/test_store
	TMPDIR=$(BUILD) $(BUILD)/test_layout
	TMPDIR=$(BUILD) $(BUILD)/test_cache
	TMPDIR=$(BUILD) TSAN_OPTIONS=halt_on_error=1 $(BUILD)/test_cache_tsan
	$(BUILD)/test_sim
	TMPDIR=$(BUILD) $(BUILD)/test_pack
	$(BUILD)/test_store
	STBL_MAC_EXPERTS_PACK=0 $(BUILD)/test_store

bench: $(BUILD)/ssd_bench
sim: $(BUILD)/expert_sim
pack: $(BUILD)/pack

clean:
	rm -rf $(BUILD)
