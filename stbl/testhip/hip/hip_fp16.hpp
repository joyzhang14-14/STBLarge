// Fake HIP headers for host-only tests (stbl/test_e4m3_codec.cpp and CI dry-runs).
// Not for real builds: real builds use the installed ROCm headers.
// Conversions here are stubs (zero); only the parse is relied on.
#pragma once
struct __half { unsigned short __x; };
inline __half __float2half_rn(float) { return __half{0}; }
inline float __half2float(__half) { return 0.f; }
