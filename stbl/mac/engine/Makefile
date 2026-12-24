# The engine module's tests (make -C stbl/mac/engine test): the library is built first by stbl/mac/Makefile.
MAC := $(abspath ..)
STBL := $(abspath ../..)
TESTS := $(abspath ../../../tests/mac/engine)
PY ?= $(firstword $(wildcard $(HOME)/src/external/mac-dsv41-venvs/engine/bin/python) python3)
BUILD := $(STBL)/build/mac/engine-tests

.PHONY: test lib event_rtt
test: lib $(BUILD)/test_config
	$(BUILD)/test_config $(TESTS)/data
	$(PY) $(TESTS)/test_api.py
	$(PY) $(TESTS)/test_python_darwin.py

lib:
	$(MAKE) -C $(MAC)

$(BUILD)/test_config: $(TESTS)/test_config.cpp $(MAC)/engine/config.cpp $(MAC)/engine/json.h $(MAC)/engine/config.h
	@mkdir -p $(dir $@)
	clang++ -O1 -g -std=c++20 -Wall -Wextra -fsanitize=address,undefined -I$(MAC) $(TESTS)/test_config.cpp $(MAC)/engine/config.cpp -o $@

# the GPU <-> host handshake the step depends on (docs/mac/engine.md, "Measured"): not part of test (it times the GPU)
event_rtt: $(BUILD)/event_rtt
	$(BUILD)/event_rtt
$(BUILD)/event_rtt: $(TESTS)/event_rtt.mm
	@mkdir -p $(dir $@)
	clang++ -O2 -std=c++20 -fobjc-arc $< -framework Metal -framework Foundation -o $@
