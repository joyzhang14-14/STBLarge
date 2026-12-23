# GPU backend: cuda (DGX Spark, the default) or hip (Strix Halo: gfx1151, ROCm). Auto-detect: nvcc present
# (on PATH or in CUDA_HOME) means cuda, so a machine with both toolkits builds the CUDA library exactly as
# before; hipcc alone (PATH or ROCM_HOME) means hip.
CUDA_HOME ?= /usr/local/cuda
ROCM_HOME ?= /opt/rocm
GPU_BACKEND ?= $(if $(shell command -v nvcc; [ -x $(CUDA_HOME)/bin/nvcc ] && echo x),cuda,$(if $(shell command -v hipcc; [ -x $(ROCM_HOME)/bin/hipcc ] && echo x),hip,cuda))
# Host-only goals need no GPU toolchain, so the parse-time errors below fire only when a goal needs one
# (every listed goal host-only, or no goal at all: the default goal builds the library).
HOST_GOALS = clean entconv entxconv f12conv f12resconv ent_decode.o gdec_cpu.o
NEED_GPU := $(if $(MAKECMDGOALS),$(filter-out $(HOST_GOALS),$(MAKECMDGOALS)),libstbl.so)
ifeq ($(GPU_BACKEND),hip)
HIPCC_FOUND := $(shell command -v hipcc; [ -x $(ROCM_HOME)/bin/hipcc ] && echo $(ROCM_HOME)/bin/hipcc)
ifneq ($(NEED_GPU),)
ifeq ($(HIPCC_FOUND),)
$(error GPU_BACKEND=hip but no hipcc found: install ROCm, or set ROCM_HOME=DIR to the ROCm directory that holds bin/hipcc)
endif
endif
NVCC ?= $(if $(shell command -v hipcc),hipcc,$(ROCM_HOME)/bin/hipcc)
# the GPU agent (rocminfo / rocm_agent_enumerator say gfx1151 on Strix Halo); no agent found stops here, named.
HIP_ARCH ?= $(or $(shell rocminfo 2>/dev/null | grep -oE 'gfx[0-9]+[a-z]*' | head -n 1),$(shell $(ROCM_HOME)/bin/rocminfo 2>/dev/null | grep -oE 'gfx[0-9]+[a-z]*' | head -n 1),$(shell $(ROCM_HOME)/bin/rocm_agent_enumerator -t GPU 2>/dev/null | grep -oE 'gfx[0-9]+[a-z]*' | head -n 1))
ifneq ($(NEED_GPU),)
ifeq ($(HIP_ARCH),)
$(error GPU_BACKEND=hip but no GPU agent found: rocminfo, $(ROCM_HOME)/bin/rocminfo and $(ROCM_HOME)/bin/rocm_agent_enumerator printed no gfx name; set HIP_ARCH=gfx1151 to build for Strix Halo anyway)
endif
endif
FLAGS = -O2 -std=c++17 --offload-arch=$(HIP_ARCH) -Xcompiler -fPIC -I. -Ihipcompat -DSTBL_HIP=1
GPU_LIBS = -lamdhip64
# PTX tensor units with no gfx1151 equivalent (issue: kernel gating). Excluded from the HIP link; their entry
# points come from core/hip_stubs.cpp, which fails them clearly. The CUDA lists below keep every unit.
HIP_EXCLUDE = kc10_gpu.o kc10_xbatch.cu p7c.cu pf_fp8gemm.cu hy4_xbatch.cu ops/gemv_fp8_b128.cu ops/prefill_bench.cu \
	ops/prefill_tree.cu ops/prefill_xsum.cu models/deepseek_v41/vision_attn.cu models/deepseek_v41/vision_cuda.cu \
	models/qwen4_exp/kernels_nvfp4.cu models/qwen4_exp/kernels_mxfp8.cu models/qwen4_exp/kernels_mxpipe.cu \
	models/qwen4_exp/kernels_xpipe.cu models/qwen4_exp/kernels_shpipe.cu models/qwen4_exp/kernels_w4pipe.cu \
	models/qwen4_exp/kernels_w4a16.cu models/qwen4_exp/kernels_vision.cu models/qwen4_exp/kernels_vattn.cu \
	prefill_strided.cu models/qwen4_exp/kernels_qsa.cu models/qwen4_exp/kernels_qsa_par.cu models/qwen4_exp/kernels_bfpipe.cu \
	models/qwen4_exp/kernels_q4pipe.cu models/qwen4_exp/kernels_xbq.cu models/qwen4_exp/vision_tower.cpp \
	models/qwen4_exp/vision_mm.cpp models/glm5_next/vision_kernels.cu models/glm5_next/vision_tower.cpp \
	models/hy_v4_flash/vision_tower.cpp models/hy_v4_flash/kernels_hvision.cu models/hy_v4_flash/kernels_mrope.cu \
	hy4_pftc.cu ops/pf_tc.cu models/deepseek_v41/kernels_pftcx.cu \
	models/inkling2/kernels_attn.cu models/inkling2/kernels_dense.cu models/inkling2/kernels_vision.cu \
	models/inkling2/kernels_mma.cu models/inkling2/kernels_xfast.cu models/inkling2/kernels_proj.cu \
	ops/head_bf16.cu \
	models/mistral_large5/kernels_ml5_xtc.cu models/mistral_large5/kernels_vision.cu \
	models/mistral_large5/kernels_ml5_mx.cu
HIP_STUBS = core/hip_stubs.cpp
# hipcc puts -x hip before every source on the link line, and clang then reads a following bare host
# object as HIP source; reset the language before the host objects (ent_decode.o, gdec_cpu.o, kc10_engine.o)
# and put it back after them (hipcc does not re-add -x hip after a user -x none, and clang then reads
# the remaining .cu files as CUDA: mixed offloading error)
HOST_OBJ_X = -x none
HIP_X = -x hip
else ifeq ($(GPU_BACKEND),cuda)
NVCC ?= $(if $(shell command -v nvcc),nvcc,$(CUDA_HOME)/bin/nvcc)
# the GPU's architecture (nvidia-smi's compute capability, 12.1 -> sm_121; sm_121 when it cannot say). The kernels need
# sm_90 or later (programmatic dependent launch).
ARCH ?= $(or $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' | sed -n 's/^\([0-9][0-9]*\)$$/sm_\1/p'),sm_121)
FLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -I.
GPU_LIBS = -lcuda
HIP_EXCLUDE =
HIP_STUBS =
HOST_OBJ_X =
HIP_X =
else
ifneq ($(NEED_GPU),)
$(error GPU_BACKEND must be cuda or hip, got '$(GPU_BACKEND)')
endif
endif
# An NVCC taken from the environment must belong to the selected backend. A wrapper name (ccache, distcc)
# passes; the other backend's compiler name stops here instead of building with the wrong flags.
ifneq ($(NEED_GPU),)
ifeq ($(GPU_BACKEND),hip)
ifeq ($(notdir $(NVCC)),nvcc)
$(error NVCC=$(NVCC) is the CUDA compiler but GPU_BACKEND=hip: unset NVCC, or set GPU_BACKEND=cuda)
endif
endif
ifeq ($(GPU_BACKEND),cuda)
ifeq ($(notdir $(NVCC)),hipcc)
$(error NVCC=$(NVCC) is the HIP compiler but GPU_BACKEND=cuda: unset NVCC, or set GPU_BACKEND=hip)
endif
endif
endif

# the kernels: a compile unit per file (S10 of the generic-engine migration), their shared device code in ops/*.cuh. The derived
# stores' kernels (KERNEL_LAST) link after everything else, so that the code before keeps its place in the library.
KERNEL_LAST = ops/expert_f12.cu ops/gemv_wv_f12.cu
# STBL_PF_XSUM's kernels and state (ops/prefill_xsum.cu): a compile unit linked after everything else (GDEC_LAST too)
XSUM_LAST = ops/prefill_xsum.cu
# Qwen4Exp's compile units (the router softmax and the BF16 output head behind ops hooks, the recipe's kernels and host-only units):
# linked last of all, so that the code before keeps its place in the library
QW_LAST = $(wildcard ops/router_softmax.cu ops/head_bf16.cu models/qwen4_exp/kernels_*.cu models/qwen4_exp/*.cpp)
# those of them with arch-specific instructions (block-scaled FP4 / FP8 MMA, e2m1 conversion): compiled one by one for the arch of
# FLAGS' -arch= (else ARCH) with the a suffix (sm_121 -> sm_121a) into objects that take their place on the link line; every other
# unit keeps FLAGS as it is
QW_ARCH = $(patsubst %a,%,$(or $(patsubst -arch=%,%,$(lastword $(filter -arch=%,$(FLAGS)))),$(ARCH)))a
#
# A model names its own such units in models/<model_type>/arch_a.mk (ARCHA_SRCS += <its files>). The qwen units keep their place
# on the link line; any other model's are linked after everything else (ARCHA_LAST). QW_ARCHA_OBJS is every such object (one rule).
ARCHA_SRCS :=
include $(sort $(wildcard models/*/arch_a.mk))
QW_ARCHA_SRCS = $(wildcard $(filter $(QW_LAST),$(ARCHA_SRCS)))
ARCHA_LAST = $(wildcard $(filter-out $(QW_LAST),$(ARCHA_SRCS)))
ARCHA_LAST_OBJS = $(ARCHA_LAST:.cu=.o)
$(foreach o,$(ARCHA_LAST_OBJS),$(eval $(o): $(wildcard $(dir $(o))*.h $(dir $(o))*.cuh)))
QW_ARCHA_OBJS = $(QW_ARCHA_SRCS:.cu=.o) $(ARCHA_LAST_OBJS)
# the Qwen vision tower's units: linked after everything else (core/leaf.cu, core/sample.cu, core/conc_rows.cu, core/upload_stage.cpp
# and DeepSeek-V4.1's VISION_LAST included), so that the code before keeps its place; the tiled attention's (STBL_QV_ATTN) last of them
QW_VISION_LAST = models/qwen4_exp/vision_tower.cpp models/qwen4_exp/vision_mm.cpp models/qwen4_exp/kernels_vision.o models/qwen4_exp/kernels_vattn.cu
# Hy4-flash's vision tower (its host unit and kernels) and its images' RoPE rows: after the Qwen tower's units and LEDGER_LAST, before
# GLM_VISION_LAST
HY_VISION_LAST = models/hy_v4_flash/vision_tower.cpp models/hy_v4_flash/kernels_hvision.cu models/hy_v4_flash/kernels_mrope.cu
QW_LINK = $(filter-out $(QW_ARCHA_SRCS) $(QW_VISION_LAST),$(QW_LAST)) $(filter-out $(QW_VISION_LAST),$(QW_ARCHA_SRCS:.cu=.o))
KERNEL_SRCS = $(filter-out $(KERNEL_LAST) $(XSUM_LAST) $(QW_LAST) $(HY_VISION_LAST) $(ARCHA_LAST),$(wildcard ops/*.cu models/*/kernels_*.cu))
KERNEL_HDRS = $(wildcard ops/*.cuh)
# a recipe's host-only compile units (models/<model_type>/*.cpp: load-time state a switch keeps out of model.cu), compiled by the
# same nvcc command and flags as safetensors.cpp and linked last, after the kernels
RECIPE_HOST = $(filter-out $(QW_LAST) $(HY_VISION_LAST) $(GLM_VISION_LAST),$(wildcard models/*/*.cpp))
# STBL_GDEC's GPU side and its x64 layout on the CPU (on by default with an x64 directory, STBL_GDEC_AUTO; core/gdec_store.cu is its engine side): compile units of their own,
# after everything else
GDEC_LAST = gdec.cu gdec_cpu.o p7c.cu kc10_gpu.o kc10_engine.o
# STBL_PF_XBATCH (Hy4-flash's layer-wise prefill by a batched kernel; default off): a compile unit of its own, linked last
HY4XB_LAST = hy4_xbatch.cu
SPLIT_SRCS = $(wildcard core/*.cu core/*.h core/*.cuh models/*/*.cu models/*/*.h models/*/*.cuh)  # scripts/split_engine.py
# every models/<model_type>/model.cuh into build/models.gen.cuh (core/parts.h): rewritten only when the model directories
# change, so a model is added by its directory alone
MODELS_GEN := $(shell sh gen_models.sh && echo build/models.gen.cuh)
# Backend stamp (same parse-time pattern): build/backend holds the backend name and changes mtime only when
# GPU_BACKEND changes value, so switching backend rebuilds libstbl.so instead of keeping the other backend's.
BACKEND_STAMP := $(shell mkdir -p build && printf '%s\n' '$(GPU_BACKEND)' > build/backend.tmp && { cmp -s build/backend.tmp build/backend 2>/dev/null || mv build/backend.tmp build/backend; } && rm -f build/backend.tmp && echo build/backend)
# STBL_PF_STRIDED's kernels and state (prefill_strided.cu): a compile unit of its own, linked after everything else
GDEC_LAST += prefill_strided.cu
# the link-line form of GDEC_LAST (same words for CUDA; under HIP the host objects move behind HOST_OBJ_X)
GDEC_LINK := $(GDEC_LAST)

# the library file name (stbl/backends.py's table: libstbl.so for CUDA, libstbl-<name>.so for the others)
ifeq ($(GPU_BACKEND),hip)
LIBSTBL = libstbl-hip.so
else
LIBSTBL = libstbl.so
endif

# a bare `make` builds the engine library, whatever rule comes first
.DEFAULT_GOAL := $(LIBSTBL)

# STBL_HEAD_ROWS's state (core/head_rows.cpp, host only, compiled as safetensors.cpp is): linked last
# STBL_PF_XBATCH's kernel and state (kc10_xbatch.cu): a compile unit of its own, linked after everything else
XBATCH_LAST = kc10_xbatch.cu
# STBL_PF_FP8GEMM (the layer-wise prefill's FP8 128-block linear layers on a tiled tensor-core GEMM; default off): a compile unit of
# its own, linked after everything else but the qwen units
PFFP8_LAST = pf_fp8gemm.cu
# the draft head's runner-up as a leaf of the verify forward (core/leaf.h; its rule, fit, kernels): a compile unit of its own, linked
# after everything else
LEAF_LAST = core/leaf.cu
# sampling's candidates on the GPU (core/sample.h; serve.py through stbl_sample_gpu): a compile unit of its own, linked after everything else
SAMPLE_LAST = core/sample.cu
# a batched forward's rows of one sequence (core/conc_rows.h; stbl_conc_top1 / _logit_at / _sample_gpu): a compile unit of its own, linked after everything else
CONC_LAST = core/conc_rows.cu
# the resident weights' copies into device memory through a pinned stage (core/upload_stage.h; host only): linked last
UPLOAD_LAST = core/upload_stage.cpp
# DeepSeek-V4.1 pure-CUDA vision encoder (ViT + Aligner; cuBLAS opened lazily via dlopen, nothing linked) and its attention: linked last
VISION_LAST = models/deepseek_v41/vision_cuda.cu models/deepseek_v41/vision_attn.cu
# the ledger of model.cu's device and pinned host buffers that stbl_close frees (core/close_ledger.h; host only): linked after the
# Qwen tower's units
LEDGER_LAST = core/close_ledger.cpp
# GLM-5.3-Flash's vision tower (models/glm5_next/vision.h; its kernels and its host object): linked after every other unit, the
# Qwen tower's included (it calls that tower's RoPE, attention and GELU), so that the code before keeps its place
GLM_VISION_LAST = models/glm5_next/vision_kernels.cu models/glm5_next/vision_tower.cpp
# STBL_PF_FAST=4's input gather for grouped BF16 GEMMs (pf_gather16.cu; core/pf_fast.cu pff_tc_items): linked after everything else
PFG16_LAST = pf_gather16.cu
# STBL_PF_FAST=4's attention kernels for Hy4-flash's prefill front (hy4_pftc.cu; models/hy_v4_flash/prefill_tc.cu): linked after everything else
HY4TC_LAST = hy4_pftc.cu
ifeq ($(GPU_BACKEND),hip)
# the HIP link drops the excluded PTX units (HIP_EXCLUDE above) and takes the stubs in their place; the
# arch-specific Qwen objects (sm_121a) have no HIP form at all, so QW_LINK carries sources only, filtered.
KERNEL_SRCS := $(filter-out $(HIP_EXCLUDE),$(KERNEL_SRCS))
KERNEL_LAST := $(filter-out $(HIP_EXCLUDE),$(KERNEL_LAST))
XSUM_LAST :=
GDEC_LAST := $(filter-out $(HIP_EXCLUDE),$(GDEC_LAST))
GDEC_LINK := $(filter %.cu %.cpp,$(GDEC_LAST)) $(HOST_OBJ_X) $(filter %.o,$(GDEC_LAST))
XBATCH_LAST :=
HY4XB_LAST :=
PFFP8_LAST :=
VISION_LAST :=
QW_VISION_LAST :=
HY_VISION_LAST :=
GLM_VISION_LAST :=
RECIPE_HOST := $(filter-out $(HIP_EXCLUDE),$(RECIPE_HOST))
QW_LINK := $(filter-out $(HIP_EXCLUDE),$(QW_LAST))
QW_ARCHA_OBJS :=
HY4TC_LAST :=
ARCHA_LAST_OBJS :=
endif
$(LIBSTBL): $(KERNEL_SRCS) $(KERNEL_LAST) $(RECIPE_HOST) $(GDEC_LAST) $(KERNEL_HDRS) model.cu safetensors.cpp ent_decode.o kernels.h prefill.cuh session.cuh safetensors.h stbl.h $(SPLIT_SRCS) $(MODELS_GEN) build/backend core/head_rows.cpp $(XBATCH_LAST) $(HY4XB_LAST) $(XSUM_LAST) $(PFFP8_LAST) $(QW_LAST) $(QW_ARCHA_OBJS) $(UPLOAD_LAST) $(VISION_LAST) $(LEDGER_LAST) $(HY_VISION_LAST) $(GLM_VISION_LAST) models/glm5_next/vision.h img_resize.o $(PFG16_LAST) $(HY4TC_LAST) $(HIP_STUBS)
	$(NVCC) $(FLAGS) -shared $(KERNEL_SRCS) model.cu safetensors.cpp $(HOST_OBJ_X) ent_decode.o $(HIP_X) $(KERNEL_LAST) $(RECIPE_HOST) $(GDEC_LINK) $(HIP_X) core/head_rows.cpp $(XBATCH_LAST) $(HY4XB_LAST) $(XSUM_LAST) $(PFFP8_LAST) $(QW_LINK) $(LEAF_LAST) $(SAMPLE_LAST) $(CONC_LAST) $(UPLOAD_LAST) $(VISION_LAST) $(QW_VISION_LAST) $(LEDGER_LAST) $(HY_VISION_LAST) $(GLM_VISION_LAST)$(if $(ARCHA_LAST_OBJS), $(ARCHA_LAST_OBJS)) $(HOST_OBJ_X) img_resize.o $(HIP_X) $(PFG16_LAST) $(HY4TC_LAST)$(HIP_STUBS:%= %) -o $@ $(GPU_LIBS) -Xlinker --no-undefined

# STBL_ENT's decode inner loop (the reader's hot path): built by the host compiler at -O3 on its own (through nvcc it would get
# -O2 and the decode would not inline: 1.13 against 4.02 GB/s a thread, a decode benchmark, 11-24); no -march / -mcpu (no difference)
ent_decode.o: ent_decode.cpp core/ent_format.h
	$(CXX) -O3 -std=c++17 -fPIC -I. -c ent_decode.cpp -o $@

# the default image backend's resize and lookup loops (stbl/vision_np.py through ctypes): integers only, built as ent_decode.o is,
# linked last
img_resize.o: img_resize.cpp
	$(CXX) -O3 -std=c++17 -fPIC -pthread -c img_resize.cpp -o $@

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
f12conv: f12conv.cpp safetensors.cpp safetensors.h convert_common.h core/f12_format.h core/f11_format.h core/crc32c.h
	$(CXX) -O2 -std=c++17 -pthread $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc) -I. f12conv.cpp safetensors.cpp -o $@

# the STBL_F12_RES converter (Hy4-flash's resident linear_gate / q_b / o_proj in their wv12 form; host only)
f12resconv: f12resconv.cpp safetensors.cpp safetensors.h convert_common.h core/wv12_format.h core/f11_format.h core/crc32c.h
	$(CXX) -O2 -std=c++17 -pthread $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc) -I. f12resconv.cpp safetensors.cpp -o $@

clean:
	rm -f libstbl.so libstbl-hip.so ent_decode.o img_resize.o kc10_gpu.o kc10_engine.o $(QW_ARCHA_OBJS) $(ARCHA_LAST_OBJS)

$(QW_ARCHA_OBJS): %.o: %.cu $(KERNEL_HDRS) kernels.h build/backend $(wildcard models/qwen4_exp/*.h models/qwen4_exp/*.cuh)
	$(NVCC) $(patsubst -arch=%,-arch=$(QW_ARCH),$(FLAGS)) -c $< -o $@

# Keep kc10 launch stubs and their guards out of the baseline device objects.
kc10_gpu.o: kc10_gpu.cu core/kc10_layout.h core/kc11_meta.h core/kc10_api.h kernels.h ops/common.cuh build/backend
	$(NVCC) $(FLAGS) -c $< -o $@

kc10_engine.o: kc10_engine.cu core/kc10_engine.h core/kc10_reader_view.h core/kc11_reader.cuh core/gdec_reader.cuh core/gdec_api.h core/kc10_layout.h core/kc10_api.h core/ent_format.h kernels.h models/glm5_next/kernels.h models/glm5_next/batch_p7.cuh build/backend
	$(NVCC) $(FLAGS) -c $< -o $@
