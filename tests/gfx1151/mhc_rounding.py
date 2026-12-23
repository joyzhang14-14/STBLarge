"""No model, NumPy or Torch required. Usage: python3 repro.py path/to/libstbl.so"""
import ctypes as c
import sys
import struct
from pathlib import Path

hip = c.CDLL('libamdhip64.so.7')
lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
ptr, integer = c.c_void_p, c.c_int
lib.stbl_hc_pre_n.argtypes = [ptr] * 3 + [integer] * 3 + [ptr]
lib.stbl_hc_post_n.argtypes = [ptr] * 5 + [integer] * 3 + [ptr]
lib.stbl_hc_pre_n.restype = lib.stbl_hc_post_n.restype = None
buffers = []


def checked(status):
    if status:
        raise RuntimeError(f'HIP error {status}')


def upload(values):
    host = (c.c_float * len(values))(*values)
    dev = ptr()
    checked(hip.hipMalloc(c.byref(dev), c.c_size_t(c.sizeof(host))))
    buffers.append(dev)
    checked(hip.hipMemcpy(dev, c.cast(host, ptr), c.c_size_t(c.sizeof(host)), 1))
    return dev


def output_bits(dev):
    checked(hip.hipGetLastError())
    checked(hip.hipDeviceSynchronize())
    result = c.c_uint32()
    checked(hip.hipMemcpy(c.byref(result), dev, c.c_size_t(4), 2))
    return result.value


# The rounded product gives an exact BF16 midpoint; the fused result falls below it.
a, x = float.fromhex('0x1.cd3594p-1'), -0.671875

def rn32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]

def bf16_bits(v):
    u = struct.unpack('<I', struct.pack('<f', v))[0]
    return (u + 32767 + ((u >> 16) & 1)) & 0xffff0000

expected = bf16_bits(rn32(0.5 + rn32(a*x)))
fused = bf16_bits(rn32(0.5 + a*x))
assert expected == 0xbdd80000 and fused == 0xbdd70000
dim = 5120
try:
    residual = upload([1.0] * dim + [x] * dim + [0.0] * (dim * 2))
    coeff = upload([0.5, a, 0.0, 0.0])
    comb = upload([0.5, 0.0, 0.0, 0.0, a] + [0.0] * 11)
    zero = upload([0.0] * dim)
    out = upload([float('nan')] * (dim * 4))
    lib.stbl_hc_pre_n(out, residual, coeff, 4, dim, 1, None)
    pre = output_bits(out)
    checked(hip.hipMemset(out, 255, c.c_size_t(4 * dim * 4)))
    lib.stbl_hc_post_n(out, zero, residual, coeff, comb, 4, dim, 1, None)
    post = output_bits(out)
    print(f'pre=0x{pre:08x} post=0x{post:08x} expected=0x{expected:08x} fused=0x{fused:08x}')
    sys.exit(0 if pre == post == expected else 1)
finally:
    for buf in buffers:
        checked(hip.hipFree(buf))
