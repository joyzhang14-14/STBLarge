# The vision tower's checks (stbl/mac/vision). vision_encode links the engine library (make -C stbl/mac first);
# check_tower.py runs it on real images against a NumPy reference (GPU and about 1.5 GiB: take the engine lock on a
# shared machine).
STBL := $(abspath ../../../stbl)
CXX := clang++
CXXFLAGS := -O2 -std=c++20 -fobjc-arc -Wall -I$(STBL)/mac -I$(STBL)
build/vision_encode: encode_main.mm $(STBL)/libstbl.dylib
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -L$(STBL) -lstbl -Wl,-rpath,$(STBL) -framework Metal -framework Foundation -o $@
clean:
	rm -rf build
