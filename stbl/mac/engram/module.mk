# Engram (docs/mac/engram.md), for stbl/mac/Makefile (docs/mac/engine.md "Build"): library sources only. The Metal
# source is embedded (engram_metal.h) and compiled at load with the core's formats.metal.h; the tests are this
# directory's Makefile (make -C stbl/mac/engram test).
MAC_SRCS += $(D)/engram_layout.cpp $(D)/engram_io.cpp $(D)/engram.mm $(D)/engram_api.mm
