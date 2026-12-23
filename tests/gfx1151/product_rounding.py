"""Checks that the HIP shim rounds __fmul_rn on its own. Needs hipcc, no GPU and no model.
Usage: python3 tests/gfx1151/product_rounding.py [path/to/hipcc]"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE = '''#include "hip_compat.h"
__global__ void probe(float *y, const float *x) {
    y[0] = __fadd_rn(__fmul_rn(x[0], x[1]), x[2]);
    y[1] = __fadd_rn(__fmul_rn(x[3], x[4]), __fmul_rn(-x[5], x[6]));  // the add becomes a subtraction
}
'''
root = Path(__file__).resolve().parents[2] / 'stbl'
hipcc = sys.argv[1] if len(sys.argv) > 1 else 'hipcc'
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'probe.cu'
    src.write_text(PROBE)
    asm = subprocess.run([hipcc, '-O2', '-std=c++17', '--offload-arch=gfx1151', f'-I{root}', f'-I{root}/hipcompat', '-DSTBL_HIP=1',
                          '--offload-device-only', '-S', '-x', 'hip', str(src), '-o', '-'],
                         check=True, capture_output=True, text=True).stdout
fused = re.findall(r'^\s*(?:[sv]_\S*fma\S*|.*:: v_dual_fma\S*).*$', asm, re.M)
muls = len(re.findall(r'\b[sv]_(?:dual_)?mul_f32', asm))
print(f'{len(fused)} fused, {muls} separate products (want 0 and 3)')
sys.exit(bool(fused) or muls != 3)
