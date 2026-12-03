CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(if $(shell command -v nvcc),nvcc,$(CUDA_HOME)/bin/nvcc)
# the GPU's architecture (nvidia-smi's compute capability, 12.1 -> sm_121; sm_121 when it cannot say). The kernels need
# sm_90 or later (programmatic dependent launch).
ARCH ?= $(or $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' | sed -n 's/^\([0-9][0-9]*\)$$/sm_\1/p'),sm_121)
FLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -I.

# the kernels: a compile unit per file (S10 of the generic-engine migration), their shared device code in ops/*.cuh. The derived
# stores' kernels (KERNEL_LAST) link after everything else, so that the code before keeps its place in the library.
KERNEL_LAST = ops/expert_f12.cu ops/gemv_wv_f12.cu
# STBL_PF_XSUM's kernels and state (ops/prefill_xsum.cu): a compile unit linked after everything else (GDEC_LAST too)
XSUM_LAST = ops/prefill_xsum.cu
KERNEL_SRCS = $(filter-out $(KERNEL_LAST) $(XSUM_LAST),$(wildcard ops/*.cu models/*/kernels_*.cu))
KERNEL_HDRS = $(wildcard ops/*.cuh)
# a recipe's host-only compile units (models/<model_type>/*.cpp: load-time state a switch keeps out of model.cu), compiled by the
# same nvcc command and flags as safetensors.cpp and linked last, after the kernels
RECIPE_HOST = $(wildcard models/*/*.cpp)
# STBL_GDEC's GPU side and its x64 layout on the CPU (on by default with an x64 directory, STBL_GDEC_AUTO; core/gdec_store.cu is its engine side): compile units of their own,
# after everything else
GDEC_LAST = gdec.cu gdec_cpu.o p7c.cu kc10_gpu.o kc10_engine.o
# STBL_PF_XBATCH (Hy4-flash's layer-wise prefill by a batched kernel; default off): a compile unit of its own, linked last
HY4XB_LAST = hy4_xbatch.cu
SPLIT_SRCS = $(wildcard core/*.cu core/*.h core/*.cuh models/*/*.cu models/*/*.h models/*/*.cuh)  # scripts/split_engine.py
# every models/<model_type>/model.cuh into build/models.gen.cuh (core/parts.h): rewritten only when the model directories
# change, so a model is added by its directory alone
MODELS_GEN := $(shell sh gen_models.sh && echo build/models.gen.cuh)
# STBL_PF_STRIDED's kernels and state (prefill_strided.cu): a compile unit of its own, linked after everything else
GDEC_LAST += prefill_strided.cu

# a bare `make` builds the engine library, whatever rule comes first
.DEFAULT_GOAL := libstbl.so

# STBL_HEAD_ROWS's state (core/head_rows.cpp, host only, compiled as safetensors.cpp is): linked last
# STBL_PF_XBATCH's kernel and state (kc10_xbatch.cu): a compile unit of its own, linked after everything else
XBATCH_LAST = kc10_xbatch.cu
libstbl.so: $(KERNEL_SRCS) $(KERNEL_LAST) $(RECIPE_HOST) $(GDEC_LAST) $(KERNEL_HDRS) model.cu safetensors.cpp ent_decode.o kernels.h prefill.cuh session.cuh safetensors.h stbl.h $(SPLIT_SRCS) $(MODELS_GEN) core/head_rows.cpp $(XBATCH_LAST) $(HY4XB_LAST) $(XSUM_LAST)
	$(NVCC) $(FLAGS) -shared $(KERNEL_SRCS) model.cu safetensors.cpp ent_decode.o $(KERNEL_LAST) $(RECIPE_HOST) $(GDEC_LAST) core/head_rows.cpp $(XBATCH_LAST) $(HY4XB_LAST) $(XSUM_LAST) -o $@ -lcuda -Xlinker --no-undefined

# STBL_ENT's decode inner loop (the reader's hot path): built by the host compiler at -O3 on its own (through nvcc it would get
# -O2 and the decode would not inline: 1.13 against 4.02 GB/s a thread, a decode benchmark, 11-24); no -march / -mcpu (no difference)
ent_decode.o: ent_decode.cpp core/ent_format.h
	$(CXX) -O3 -std=c++17 -fPIC -I. -c ent_decode.cpp -o $@

# STBL_GDEC's x64 layout on the CPU (its decode threads' inner loop): built as ent_decode.o is
gdec_cpu.o: gdec_cpu.cpp core/entx_format.h core/entx_fast.h core/gdec_api.h core/ent_format.h core/p7_format.h core/crc32c.h
	$(CXX) -O3 -std=c++17 -fPIC -I. -c gdec_cpu.cpp -o $@

# the STBL_ENT converter (host only): `stblarge ent-convert` runs it
entconv: entconv.cpp safetensors.cpp safetensors.h convert_common.h ordered_writer.h core/ent_format.h core/crc32c.h
	$(CXX) -O2 -std=c++17 -pthread $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc) -I. entconv.cpp safetensors.cpp -o $@

# the x64 converter (host only): an STBL_ENT directory (entconv's output) into the x64 layout STBL_GDEC / STBL_GDEC_P7 read
entxconv: entxconv.cpp ordered_writer.h core/entx_format.h core/ent_format.h core/p7_format.h core/crc32c.h
	$(CXX) -O3 -std=c++17 -pthread -I. -Icore entxconv.cpp -o $@

# the f12 converter (STBL_F12; host only): `stblarge f12-convert` runs it
f12conv: f12conv.cpp safetensors.cpp safetensors.h convert_common.h core/f12_format.h core/crc32c.h
	$(CXX) -O2 -std=c++17 -pthread $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc) -I. f12conv.cpp safetensors.cpp -o $@

# the STBL_F12_RES converter (Hy4-flash's resident linear_gate / q_b / o_proj in their wv12 form; host only)
f12resconv: f12resconv.cpp safetensors.cpp safetensors.h convert_common.h core/wv12_format.h core/crc32c.h
	$(CXX) -O2 -std=c++17 -pthread $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc) -I. f12resconv.cpp safetensors.cpp -o $@

clean:
	rm -f libstbl.so ent_decode.o kc10_gpu.o kc10_engine.o

# Keep kc10 launch stubs and their guards out of the baseline device objects.
kc10_gpu.o: kc10_gpu.cu core/kc10_layout.h core/kc11_meta.h core/kc10_api.h kernels.h ops/common.cuh
	$(NVCC) $(FLAGS) -c $< -o $@

kc10_engine.o: kc10_engine.cu core/kc10_engine.h core/kc10_reader_view.h core/kc11_reader.cuh core/gdec_reader.cuh core/gdec_api.h core/kc10_layout.h core/kc10_api.h core/ent_format.h kernels.h models/glm5_next/kernels.h models/glm5_next/batch_p7.cuh
	$(NVCC) $(FLAGS) -c $< -o $@
