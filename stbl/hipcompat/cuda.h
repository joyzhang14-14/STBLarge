// HIP build only; see cuda_runtime.h in this directory. Driver-API call sites stay compiled out
// on HIP (memguard, direct slots); hip_compat.h provides the opaque types their headers name.
#pragma once
#include "hip_compat.h"
