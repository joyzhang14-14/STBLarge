# stbl/mac/attn: the attention module's tests (the library build takes module.mk). `make test` runs the tests
# (tests/mac/attn), `make bench` the timings (wants the GPU to itself).
CXX ?= clang++
# core, the engine's types and linear from this tree (stbl/mac)
MAC := ..
CORE_SRC := $(MAC)/core
INC := -I$(MAC) -I. -I../../../tests/mac/attn
CXXFLAGS := -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter $(INC) \
            -DSTBL_MAC_CORE_SRC_DIR='"$(abspath $(CORE_SRC))"'
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS := -framework Metal -framework Foundation -pthread
TESTS := ../../../tests/mac/attn
B := build

OBJS := $(B)/attn.o $(B)/attn_core.o $(B)/linear.o $(B)/metal_sources.o $(B)/mac_ctx.o $(B)/safetensors.o
TEST_BIN := $(B)/test_attn

.PHONY: all test test-unit test-layers test-real test-api bench pieces clean
all: $(TEST_BIN)

$(B)/metal_sources.cpp: attn.metal $(MAC)/linear/linear.metal embed_test.py
	@mkdir -p $(B)
	python3 embed_test.py $@ attn/attn.metal=attn.metal linear/linear.metal=$(MAC)/linear/linear.metal
$(B)/metal_sources.o: $(B)/metal_sources.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/attn.o: attn.mm attn.h attn_core.h
	@mkdir -p $(B)
	$(CXX) $(OBJCXXFLAGS) -c attn.mm -o $@
$(B)/attn_core.o: attn_core.mm attn_core.h attn_internal.h $(MAC)/linear/linear.h
	@mkdir -p $(B)
	$(CXX) $(OBJCXXFLAGS) -c attn_core.mm -o $@
$(B)/linear.o: $(MAC)/linear/linear.mm $(MAC)/linear/linear.h
	@mkdir -p $(B)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@
$(B)/mac_ctx.o: $(CORE_SRC)/mac_ctx.mm
	@mkdir -p $(B)
	$(CXX) $(OBJCXXFLAGS) -I$(CORE_SRC) -c $< -o $@
$(B)/safetensors.o: $(CORE_SRC)/safetensors.cpp
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -I$(CORE_SRC) -c $< -o $@
$(B)/ref.o: $(TESTS)/ref.cpp $(TESTS)/ref.h
	@mkdir -p $(B)
	$(CXX) -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -c $(TESTS)/ref.cpp -o $@
$(TEST_BIN): $(TESTS)/test_attn.mm $(TESTS)/ref.h $(OBJS) $(B)/ref.o
	$(CXX) $(OBJCXXFLAGS) $(TESTS)/test_attn.mm $(OBJS) $(B)/ref.o $(LDFLAGS) -o $@

# every piece, the synthetic layer stack (decode, verify, rollback), real layers of the checkpoint, the engine interface
test: $(TEST_BIN)
	./$(TEST_BIN) unit layers real api
test-unit: $(TEST_BIN)
	./$(TEST_BIN) unit
test-layers: $(TEST_BIN)
	./$(TEST_BIN) layers
test-real: $(TEST_BIN)
	./$(TEST_BIN) real
test-api: $(TEST_BIN)
	./$(TEST_BIN) api
# µs per layer at decode, contexts 1K / 8K / 32K, and per piece
bench: $(TEST_BIN)
	./$(TEST_BIN) bench pieces

clean:
	rm -rf $(B)
