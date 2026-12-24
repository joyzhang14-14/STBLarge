# The Mac engine: stbl/libstbl.dylib, the C interface of stbl/stbl.h for DeepSeek-V4.1 on Metal (docs/mac/engine.md).
#
#   make -C stbl/mac            the library (stbl/libstbl.dylib)
#   make -C stbl/mac test       every module's tests (make -C stbl/mac/<module> test), the engine's, serve.py's (stand-in)
#   make -C stbl/mac test-model the suites that load the model (engine lock first on a shared machine); test-all: both
#   make -C stbl/mac modules    which modules are built in and which are stubs
#   make -C stbl/mac clean
#
# Module convention (docs/mac/engine.md, "Build"): a module is built into the library when its directory has a module.mk.
# This Makefile includes it with D set to the module's directory (relative to stbl/mac), and the module.mk appends to
#   MAC_SRCS      its library sources (.cpp / .mm), as $(D)/file
#   MAC_METAL     its Metal sources (.metal), embedded into the library as text and compiled at load by core
#   MAC_METAL_H   headers those sources #include by "<module>/<file>" (inlined when embedded: the run-time compiler has no
#                 include path)
#   MAC_FLAGS     extra compile flags (rare), MAC_LIBS extra link flags (frameworks)
# and nothing else (no rules, no targets: its tests are its own Makefile's). These variables are simple (:=), so $(D) is
# expanded when the line is read. A module without module.mk is replaced by the engine's stub of it
# (stbl/mac/engine/stubs/<module>/: the interface the engine expects, every call failing with "not implemented yet"), and its
# stub header comes first on the include path, so "<module>/<module>.h" names the real header once the module is in.

MAC := $(abspath .)
STBL := $(abspath ..)
OUT := $(STBL)/libstbl.dylib
BUILD := $(STBL)/build/mac

# every module the engine calls; engine is always in. core has no stub: while stbl/mac/core/module.mk is missing, its shared
# copy (CORE_SHARED: mac_ctx.mm, safetensors.cpp, published by the core module) is built in instead.
MODULES := linear experts attn block engram dspark prefill vision
PRESENT := $(foreach m,$(MODULES),$(if $(wildcard $(MAC)/$(m)/module.mk),$(m)))
STUBS := $(filter-out $(PRESENT),$(MODULES))
# (core's sources in the tree without a module.mk of its own: those, as its shared copy would be)
CORE_SHARED ?= $(if $(wildcard $(MAC)/core/mac_ctx.mm),$(MAC)/core,$(HOME)/src/external/mac-dsv41-shared/core)
ifneq ($(wildcard $(MAC)/core/module.mk),)
CORE_FROM := stbl/mac/core
PRESENT := core $(PRESENT)
else ifneq ($(wildcard $(CORE_SHARED)/mac_ctx.mm),)
CORE_FROM := $(CORE_SHARED) (its sources; no module.mk)
else
$(error stbl/mac/core/module.mk is missing and there is no shared copy of core in $(CORE_SHARED): the engine needs core)
endif

MAC_SRCS :=
MAC_METAL :=
MAC_METAL_H :=
MAC_FLAGS :=
MAC_LIBS :=
$(foreach m,engine $(PRESENT),$(eval D := $(m))$(eval include $(MAC)/$(m)/module.mk))
MAC_SRCS += $(foreach m,$(STUBS),engine/stubs/$(m)/$(m)_stub.mm)
# core's shared copy: its sources outside this tree, "core/mac_ctx.h" from its parent directory
SHARED_OBJS :=
ifeq ($(wildcard $(MAC)/core/module.mk),)
SHARED_OBJS := $(BUILD)/core-shared/mac_ctx.mm.o $(BUILD)/core-shared/safetensors.cpp.o
MAC_FLAGS += -I$(abspath $(CORE_SHARED)/..) -DSTBL_MAC_CORE_SRC_DIR='"$(abspath $(CORE_SHARED))"'
endif

CXX := clang++
# -ffp-contract=off: no fused multiply-adds the source does not write (host reference arithmetic stays as written)
CXXFLAGS := -O2 -g -std=c++20 -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -ffp-contract=off -pthread \
	$(foreach m,$(STUBS),-I$(MAC)/engine/stubs/$(m)/include) -I$(MAC) -I$(STBL) $(MAC_FLAGS) \
	-DSTBL_MAC_STUBS='"$(STUBS)"'
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS := -dynamiclib -install_name @rpath/libstbl.dylib -framework Metal -framework Foundation $(MAC_LIBS)

OBJS := $(patsubst %,$(BUILD)/%.o,$(MAC_SRCS)) $(BUILD)/metal_sources.cpp.o $(SHARED_OBJS)
DEPS := $(OBJS:.o=.d)

ANE_OUT := $(if $(wildcard $(shell xcrun --show-sdk-path 2>/dev/null)/System/Library/Frameworks/CoreAI.framework),$(STBL)/libstbl_ane.dylib $(STBL)/stbl_ane_helper)
.PHONY: all lib ane test test-model test-all modules clean
.DEFAULT_GOAL := all
all: $(OUT) $(ANE_OUT)
lib: $(OUT)

# the ANE path's Core AI bridge (stbl/mac/ane, docs/mac/ane.md): Swift, its own dylib, loaded by libstbl.dylib with dlopen
# only when STBL_MAC_ANE=1. Built when the SDK has Core AI (macOS 27); otherwise skipped (the ANE path then reports it).
ane: $(ANE_OUT)
$(STBL)/libstbl_ane.dylib: $(MAC)/ane/ane_bridge.swift
	xcrun swiftc -O -emit-library -parse-as-library -module-name stbl_ane -Xlinker -install_name -Xlinker @rpath/libstbl_ane.dylib $< -o $@
# the process that holds the ANE models during an ANE prefill (ane_proc.h): its exit frees their memory
$(STBL)/stbl_ane_helper: $(MAC)/ane/ane_helper.mm $(MAC)/ane/ane.mm $(MAC)/ane/ane.h $(MAC)/ane/ane_proc.h
	$(CXX) -O2 -std=c++20 -fobjc-arc -Wall -o $@ $(MAC)/ane/ane_helper.mm $(MAC)/ane/ane.mm -framework Metal -framework Foundation

$(OUT): $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^
	@echo "built $(OUT) (core: $(CORE_FROM); modules in: $(or $(strip $(PRESENT)),none); stubs: $(or $(STUBS),none))"

$(BUILD)/%.cpp.o: $(MAC)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/%.mm.o: $(MAC)/%.mm
	@mkdir -p $(dir $@)
	$(CXX) $(OBJCXXFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/core-shared/%.mm.o: $(CORE_SHARED)/%.mm
	@mkdir -p $(dir $@)
	$(CXX) $(OBJCXXFLAGS) -I$(CORE_SHARED) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/core-shared/%.cpp.o: $(CORE_SHARED)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -I$(CORE_SHARED) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

# the Metal sources as one table of (name, text), their "<module>/x.metal.h" includes inlined (engine/embed_metal.py)
$(BUILD)/metal_sources.cpp: $(MAC)/engine/embed_metal.py $(addprefix $(MAC)/,$(MAC_METAL) $(MAC_METAL_H)) $(MAKEFILE_LIST)
	@mkdir -p $(dir $@)
	python3 $(MAC)/engine/embed_metal.py --root $(MAC) --out $@ $(MAC_METAL)

$(BUILD)/metal_sources.cpp.o: $(BUILD)/metal_sources.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

modules:
	@echo "core:  $(CORE_FROM)"
	@echo "in:    $(or $(strip $(PRESENT)),none)"
	@echo "stubs: $(or $(STUBS),none)"

# each present module's own tests, then the engine's (the library first: the engine's tests load it), then serve.py's on
# the stand-in library (no weights). test-model: the suites that load the model (about 90 GiB: on a shared machine take the
# engine lock first; STBL_MEM_CAP_GIB=90 by default). test-all: both.
PY ?= $(firstword $(wildcard $(STBL)/../.venv/bin/python) python3)
TESTS := $(abspath $(STBL)/../tests/mac)
test: $(OUT)
	@set -e; for m in $(PRESENT); do if [ -f $(MAC)/$$m/Makefile ]; then echo "== $$m"; $(MAKE) -C $(MAC)/$$m test; fi; done
	@echo "== engine"; $(MAKE) -C $(MAC)/engine test
	@echo "== serve (stand-in library)"; $(PY) $(STBL)/test_serve.py && $(PY) $(TESTS)/serve/test_harden.py && $(PY) $(TESTS)/serve/test_kv_shared.py

test-model: $(OUT)
	@set -e; export STBL_MEM_CAP_GIB=$${STBL_MEM_CAP_GIB:-90}; \
	echo "== rowcount"; if [ -d $(STBL)/../bench/inputs ]; then $(PY) $(TESTS)/engine/rowcount.py; \
	else echo "rowcount: skipped (no bench/inputs: copy it from another checkout)"; fi; \
	echo "== faults"; $(PY) $(TESTS)/engine/faults.py; \
	echo "== prefill_bits"; $(PY) $(TESTS)/engine/prefill_bits.py

test-all: test test-model

clean:
	rm -rf $(BUILD) $(OUT)

-include $(DEPS)
