# stbl/mac/linear: included by stbl/mac/Makefile with D = this directory (docs/mac/engine.md, "Build and the module
# convention"). linear.mm finds linear.metal's text in stbl_mac_metal_sources (MAC_METAL), else embedded, else on disk.
MAC_SRCS += $(D)/linear.mm $(D)/routed.mm
MAC_METAL += $(D)/linear.metal
