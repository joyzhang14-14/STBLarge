// Fake HIP headers for host-only tests (stbl/test_e4m3_codec.cpp and CI dry-runs).
// Not for real builds: real builds use the installed ROCm headers.
// Conversions here are stubs (truncating); only the parse is relied on.
#pragma once
#include <cstdint>
struct __hip_bfloat16 { unsigned short __x; };
inline __hip_bfloat16 __float2bfloat16(float f) { __hip_bfloat16 b; uint32_t u; __builtin_memcpy(&u,&f,4); b.__x = (unsigned short)(u>>16); return b; }
inline float __bfloat162float(__hip_bfloat16 b) { uint32_t u = (uint32_t)b.__x<<16; float f; __builtin_memcpy(&f,&u,4); return f; }
inline unsigned short __bfloat16_as_ushort(__hip_bfloat16 b) { return b.__x; }
