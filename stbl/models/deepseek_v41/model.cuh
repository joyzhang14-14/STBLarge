// DeepSeek-V4.1-Flash's entry header (core/parts.h): its files at the parts of the engine's compile unit, in the order they
// had among the core's before the parts existed.
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "vision_cuda.h"
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_UPLOAD
#include "weights.cu"
#elif STBL_MODEL_PART == STBL_PART_MOE
#include "ffn_front.cu"
#elif STBL_MODEL_PART == STBL_PART_ATTN
#include "attn_dsa.cu"
#elif STBL_MODEL_PART == STBL_PART_ROWS
#include "engram.cu"
#include "guess_front.cu"
#elif STBL_MODEL_PART == STBL_PART_GUESS
#include "dspark.cu"
#elif STBL_MODEL_PART == STBL_PART_SPEC
#include "experts.cu"
#elif STBL_MODEL_PART == STBL_PART_HEAD
#include "dspark_load.cu"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "recipe.cu"
#include "load.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"deepseek_v41", "DeepseekV41ForCausalLM", deepseek_v41_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill_index.cu"
#include "prefill_dense.cu"
#include "prefill_cluster.cu"  // cluster support: the split prefill
#elif STBL_MODEL_PART == STBL_PART_API
#include "vision_api.cu"
#endif
