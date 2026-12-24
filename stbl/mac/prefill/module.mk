# stbl/mac/prefill in the engine's library (docs/mac/engine.md, section 5): sources only. prefill.metal is read at load
# from this directory (or embedded when the module's own Makefile has generated build/prefill.metal.inc).
MAC_SRCS += $(D)/prefill.mm $(D)/pf_kernels.mm $(D)/pf_plan.cpp $(D)/pf_ane.mm ane/ane.mm
MAC_METAL += $(D)/prefill.metal
