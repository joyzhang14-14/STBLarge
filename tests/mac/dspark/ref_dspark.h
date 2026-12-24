// A CPU reference of the DSpark drafter from the official implementation (inference/model.py: DSparkBlock, DSparkAttention,
// DSparkMarkovHead, DSparkConfidenceHead, Transformer.forward_spec; kernel.py: act_quant, sparse_attn, hc_split_sinkhorn,
// fp8_gemm / fp4_gemm): products and reductions in FP64, the official rounding points kept (BF16 activations, FP8 act_quant
// of a quantized linear's input, BF16 attention probabilities for the PV product). It reads the drafter's own weight bytes
// (Drafter::tensor), so it checks the kernels and the sequencing, not the loading.
// The output head is the CUDA engine's FP8 copy (head8) as the drafter's; the official uses the BF16 head in FP32.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "../../../stbl/mac/dspark/drafter.h"

namespace dspark_ref {

struct Out {
    std::vector<float> features, head_in, logits;  // [n][dim], [n][dim], [n][vocab] (logits without the Markov bias)
    std::vector<int> ids;                          // greedy drafts (argmax of logits + bias, ties to the lower id)
    std::vector<double> margin;                    // top 1 - top 2 of logits + bias
    std::vector<float> conf;
    std::vector<int> route;            // [blocks][n][topk] the routed experts
    std::vector<float> scores;         // [blocks][n][experts] the router's products
    std::vector<double> route_gap;     // [blocks][n] key of the topk-th expert - key of the next (a near tie when small)
};

class Ref {
   public:
    // fp32_reverse: the products of every linear summed in FP32 from the last column to the first (the same math in another
    // order and precision: how far the reference moves from itself, the yardstick for the GPU's distance from it)
    explicit Ref(const stbl::mac::dspark::Drafter &d, bool fp32_reverse = false);
    // the window rows of position p from its target features mh [T][dim] (DSparkAttention's main_kv, written at p % window)
    void feed(int p, const float *mh);
    // the drafts after `token` with the last position i = pos - 1 (forward_spec at start_pos = i, block of n)
    Out draft(int pos, int token, int n, bool with_head = true) const;
    const std::vector<float> &window(int b) const { return win_[b]; }
    void set_window(int b, const std::vector<float> &w) { win_[b] = w; }
    // intermediate values of the last block of the last draft (tests)
    mutable std::map<std::string, std::vector<float>> dbg;

   private:
    const stbl::mac::dspark::Drafter &d_;
    bool rev_ = false;
    stbl::mac::dspark::Config c_;
    std::vector<std::vector<float>> win_;
};

}  // namespace dspark_ref
