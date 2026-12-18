// HIP build only (Makefile -Ihipcompat under GPU_BACKEND=hip): CUDA header names resolve to the
// compat layer, which includes the HIP runtime and maps the names the kernels use.
#pragma once
#include "hip_compat.h"
