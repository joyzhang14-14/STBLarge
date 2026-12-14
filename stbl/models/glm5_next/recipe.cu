// The GLM-5.3-Flash recipe (core/recipe.h): zai-org/GLM-5.3-Flash @ 46a050b (official FP8 checkpoint), text only, greedy.
// Reference: Transformers @ 671aa77 modeling_glm5_next.py (Glm5NextTextDecoderLayer.forward) with its pure-torch fallbacks
// (no fla, no kernels, no DeepGEMM) and the FP8 linear layers as integrations/finegrained_fp8.py's dynamic W8A8 block path
// (ops/gemv_fp8_b128.cu). A layer: attn_hc (mHC) pre + input_layernorm; KDA (34 layers, models/glm5_next/attn.cu) or MLA
// with the DSA k-pool indexer (11 layers, NoPE); attn_hc's merge; ffn_hc pre + post_attention_layernorm; the dense FFN (layers
// 0 .. 2) or the MoE (the core's sigmoid router, 288 routed experts, the shared expert; the routing weights on the experts'
// outputs, summed by expert id); ffn_hc's merge. After the last layer hc_head (the streams' mean) and model.norm give the
// output head's input. The draft head is the MTP layer (models/glm5_next/mtp.cu, after vLLM @ ecc827e).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

extern int g_glm_xw;
// The FP8 128 blocks' dot product (ops/gemv_fp8_b128.cu `dot`): 1, the official Triton kernel's chain of four e4m3 MMAs.
constexpr int kGlmFp8Dot = 1;

class GlmRecipe final : public Recipe {
   public:
    const char *name() const override { return "glm5_next"; }
    // the FP8 format (quantization_config, top level of config.json) next to text_config's records
    void meta(CkptMeta &g, const std::string &dir) const override {
        g.add_json(dir + "/config.json", "quantization_config", "quantization_config.");
    }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/glm5_next/load.cu
    LayerKind layer_kind(const stbl_model *m, int il) const override {
        return glm_of(m)->c.dense[il] ? LayerKind::kDense : LayerKind::kMoE;
    }
    void dense_ffn(stbl_model *m, int il, const float *x, int n) override;
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    void front(stbl_model *m, int il, int n, int part) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    bool lookahead(const stbl_model *m) const override { return glm_of(m)->lens; }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    void state(stbl_model *m, StateList &s) const override;
    void state_fold(stbl_model *m) override;
    const ExpertOp &expert_op(int il) const override;
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    bool guesses() const override { return true; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override;
    void guess_front(stbl_model *m, int t, int n) override;
    // the layer-wise prefill (models/glm5_next/prefill.cu)
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    bool pf_dense_layers() const override { return true; }
    void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;  // models/glm5_next/mtp.cu
    double load_reserve_gib(const stbl_model *m, const std::string &dir) const override;     // models/glm5_next/load.cu
    void close(stbl_model *m) override { stbl_qv_mm_forget(m); }  // the model's images (vision_mm.cpp), its forwards over
};

// ---- linear layers
// y [n][rows] = W x (x [n][k] rows `xs` floats apart): BF16 weights by the multi-column BF16 GEMV (any n: 8 a launch, the
// prefill's lane-strided GEMM past 8, each column as stbl_gemv_bf16 computes it), FP8 weights on x quantized per 128 into
// qa (QA128, rows stbl_qa128_floats(k) apart) unless quantized is given (QA128 rows qs floats apart). BF16 outputs.
void glm_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa, const float *quantized = nullptr,
              size_t qs = 0) {
    if (n <= 0) return;
    if (!l.fp8) {
        if (n <= kMaxPos && xs == (size_t)l.k) stbl_gemv_bf16_n(y, l.w, x, xs, l.rows, l.k, 1, 0, n, m->st);
        else stbl_pf_strided(y, l.w, 1, nullptr, x, (int)xs, l.rows, l.rows, l.k, n, 1, 0, m->st);
        return;
    }
    if (!quantized) {
        qs = stbl_qa128_floats(l.k);
        stbl_act_quant_b128(qa, qs, x, xs, l.k, n, m->st);
        quantized = qa;
    }
    stbl_gemv_fp8b_n(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, kGlmFp8Dot, m->st);
}

// GLM's FP8 MLP (Glm5NextTextMLP: dense layers, shared expert) on x [n][dim] into out [n][dim]: gate and up on the input
// quantized once, the clamped SwiGLU in BF16 quantized for down (stbl_glm_swiglu_q), down. g, u, mid: [n][inter] scratch.
void glm_mlp(stbl_model *m, const GLinear &gate, const GLinear &up, const GLinear &down, const float *x, float *out, int n, float *qa,
             float *g, float *u, float *mid) {
    const Cfg &c = m->c;
    const size_t qs = stbl_qa128_floats(c.dim);
#ifndef STBL_HIP  // FP8 checkpoints never load on HIP; the BF16-shaped linears inside one ignore the quantized row
    stbl_act_quant_b128(qa, qs, x, c.dim, c.dim, n, m->st);
#endif
    glm_gemv(m, gate, g, nullptr, 0, n, nullptr, qa, qs);
    glm_gemv(m, up, u, nullptr, 0, n, nullptr, qa, qs);
    stbl_glm_swiglu_q(mid, g, u, gate.rows, n, gate.rows, c.swiglu_limit, m->st);
    glm_gemv(m, down, out, nullptr, 0, n, nullptr, mid, gate.rows);
}

// sigmoid scores in fp32 (Glm5NextTextTopkRouter: the fp32 router), top k of score + bias, w = s / (sum + 1e-20) *
// routed_scaling_factor on the routed experts' outputs (fp8_grouped_mm_experts_forward: proj_out * sample_weights.to(bf16)); sum:
// topk_weights.sum(dim=-1) as torch adds the K fp32 weights on the GPU, a halving tree in the order torch.topk hands them over
// (SumRule::kPairTree; the tree test_glm_ops.py's probe finds).
RouterSpec GlmRecipe::router(const CkptMeta &g) const {
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid, r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput;
    r.sum_rule = SumRule::kPairTree;
    r.n_group = (int)g.u32("n_group"), r.topk_group = (int)g.u32("topk_group");
    r.scale = g.f32("routed_scaling_factor");
    if (g.strs("scoring_func") != std::vector<std::string>{"sigmoid"}) throw std::runtime_error("glm5_next: scoring_func");
    return r;
}

// A sequence's start (position 0) zeroes the KDA states; the embeddings into every copy of the stream (Glm5NextTextModel.forward:
// inputs_embeds expanded to hc_mult streams); the tokens kept for the draft head. A leaf hung for this forward (core/leaf.h, its
// last token): its column and depth for the attention's middle (attn.cu glm_leaf_mid).
void glm_zero_states(stbl_model *m) {
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    for (const GlmLayer &y : s.layer)
        if (y.kda) {
            CK(cudaMemsetAsync(y.S, 0, (size_t)h.kda_heads * h.kda_hd * h.kda_hd * 4, m->st));
            CK(cudaMemsetAsync(y.ring, 0, (size_t)h.ring * 3 * h.kda_heads * h.kda_hd * 4, m->st));
        }
}

void GlmRecipe::begin(stbl_model *m, const int *tokens, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    if (m->pos == 0) glm_zero_states(m);
    s.lf_col = -1, s.lf_dep = 0;
    if (m->leaf)
        if (const int d = stbl_leaf_armed(m->leaf, m->pos, n, tokens)) s.lf_col = n - 1, s.lf_dep = d;
    s.tokens.assign(tokens, tokens + n);
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
    s.mm = stbl_qv_mm_find(m);
    if (s.mm) stbl_qv_mm_embed(s.mm, m->h, m->pos, n, c.dim, c.hc, m->st);  // image tokens: their features (masked_scatter)
}

// The mHC coefficients of site q (0 attention, 1 ffn) of layer W on the streams S, and the sublayer input: pre-collapse into
// hcin, then the norm into out.
void glm_hc_in(stbl_model *m, const GlmLayer &W, int q, const float *S, float *pre, float *post, float *comb, const float *norm,
               float *out, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    stbl_glm_hc_coef(pre, post, comb, S, W.hc_fn[q], W.hc_scale[q], W.hc_base[q], c.hc, c.dim, s.c.sinkhorn, c.eps, s.c.hc_eps, n,
                     s.part, m->st);
    stbl_hy_ihc_pre(s.hcin, S, pre, c.hc, c.dim, n, m->st);
    stbl_hy_rms_norm(out, c.dim, s.hcin, c.dim, norm, n, c.dim, c.eps, m->st);
}

void glm_attn_pre(stbl_model *m, const GlmLayer &W, const float *x, int n);              // models/glm5_next/attn.cu
void glm_attn_mid(stbl_model *m, GlmLayer &W, int n, int pos0, bool guess);
void glm_attn_post(stbl_model *m, const GlmLayer &W, int n, float *out);

// Part 0 (a graph segment): attn_hc and input_layernorm on the stream h, the attention's projections; part 1 (plain launches:
// what depends on the position and the recurrent states' pending count): KDA's convolution and recurrence, or MLA's indexer,
// attention and cache writes; part 2 (a graph segment): the attention's output projection into sub, attn_hc's merge into res,
// ffn_hc and post_attention_layernorm on res into xn (the FFN input; the routers read it).
void GlmRecipe::front(stbl_model *m, int il, int n, int part) {
    GlmState &s = *glm_of(m);
    const GlmLayer &W = s.layer[il];
    const Cfg &c = m->c;
    if (part == 0) {
        mark(m, T_HC);
        glm_hc_in(m, W, 0, m->h, s.pre[0], s.post[0], s.comb[0], W.in_norm, s.x, n);
        mark(m, T_ATTN);
        glm_attn_pre(m, W, s.x, n);
    } else if (part == 1) {
        glm_attn_mid(m, s.layer[il], n, m->pos, false);
    } else {
        glm_attn_post(m, W, n, m->sub);
        mark(m, T_HC);
        stbl_glm_hc_post(m->res, m->h, m->sub, s.post[0], s.comb[0], c.hc, c.dim, n, m->st);
        glm_hc_in(m, W, 1, m->res, s.pre[1], s.post[1], s.comb[1], W.post_norm, m->xn, n);
    }
}

// ffn_hc's merge: the stream for the next layer into h.
void GlmRecipe::back(stbl_model *m, int il, int n) {
    GlmState &s = *glm_of(m);
    stbl_glm_hc_post(m->h, m->res, m->sub, s.post[1], s.comb[1], m->c.hc, m->c.dim, n, m->st);
}

void GlmRecipe::dense_ffn(stbl_model *m, int il, const float *x, int n) {
    GlmState &s = *glm_of(m);
    const GlmLayer &W = s.layer[il];
    mark(m, T_SHARED);
    glm_mlp(m, W.d_gate, W.d_up, W.d_down, x, m->sub, n, s.qa, s.dg, s.du, s.mid);
}

void GlmRecipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    GlmState &s = *glm_of(m);
    const GlmLayer &W = s.layer[il];
    glm_mlp(m, W.sh_gate, W.sh_up, W.sh_down, x, m->moe_out, n, s.qa2, s.dg, s.du, s.mid);
}

// The look-ahead lens (STBL_LENS; DeepSeek-V4.1's, models/deepseek_v41/ffn_front.cu lens_input, on GLM's mHC): layer il + 1's
// router input guessed from res, the streams after layer il's attention (before its FFN merge): layer il + 1's attention-side
// pre coefficients computed on them, the collapse, and layer il + 1's FFN norm (post_attention_layernorm), as its router will
// read its own FFN input. Queued in moe_front's graph segment; the core scores the next layer's router on it for the prefetch.
// Not a core / ops lens: it is three calls of the recipe's own mHC kernels (GLM's mixes normalize before the dot and merge in
// BF16, DeepSeek's do neither), so each recipe keeps its own few lines.
const float *GlmRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    if (il + 1 >= c.layers) return nullptr;
    const GlmLayer &T = s.layer[il + 1];
    stbl_glm_hc_pre_only(s.lens_pre, res, T.hc_fn[0], T.hc_scale[0], T.hc_base[0], c.hc, c.dim, c.eps, s.c.hc_eps, n, s.lens_part, m->st);
    stbl_hy_ihc_pre(s.lens_t0, res, s.lens_pre, c.hc, c.dim, n, m->st);
    stbl_hy_rms_norm(s.lens_xn, c.dim, s.lens_t0, c.dim, T.post_norm, n, c.dim, c.eps, m->st);
    return s.lens_xn;
}

// hc_head (the mean of the streams) and model.norm: the output head's input into xn.
void GlmRecipe::final_hidden(stbl_model *m, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    stbl_glm_hc_mean(s.hcin, m->h, c.hc, c.dim, n, m->st);
    stbl_hy_rms_norm(m->xn, c.dim, s.hcin, c.dim, m->out_norm, n, c.dim, c.eps, m->st);
}

// The stall-time guess (core/moe_guess.cu): layer il's merge from the guessed sum into sp_h (the waiting layer's coefficients are
// only read); layer t's front half on sp_h with the guess's own coefficients, stream and attention output, its KDA read-only
// (the pending positions folded in registers, nothing written) and its MLA's cache rows saved and put back (guess_save).
void GlmRecipe::guess_back(stbl_model *m, int il, const float *sum, int n) {
    GlmState &s = *glm_of(m);
    stbl_glm_hc_post(m->sp_h, m->res, sum, s.post[1], s.comb[1], m->c.hc, m->c.dim, n, m->st);
}

void GlmRecipe::guess_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    GlmLayer &W = s.layer[t];
    glm_hc_in(m, W, 0, m->sp_h, s.sp_pre[0], s.sp_post[0], s.sp_comb[0], W.in_norm, s.x, n);
    glm_attn_pre(m, W, s.x, n);
    if (!W.kda) guess_save(m, t, m->pos, n);
    glm_attn_mid(m, W, n, m->pos, true);
    if (!W.kda) guess_restore(m);
    glm_attn_post(m, W, n, s.sp_sub);
    stbl_glm_hc_post(s.sp_res, m->sp_h, s.sp_sub, s.sp_post[0], s.sp_comb[0], c.hc, c.dim, n, m->st);
    glm_hc_in(m, W, 1, s.sp_res, s.sp_pre[1], s.sp_post[1], s.sp_comb[1], W.post_norm, m->sp_xn, n);
}

// Every KDA layer's recurrent state (kRecurrent: one row per head) and convolution input ring; every MLA layer's latent rows,
// index key and gate score rings and pooled keys (kpool positions per row).
void GlmRecipe::state(stbl_model *m, StateList &s) const {
    const GlmState &y = *glm_of(m);
    const GlmCfg &h = y.c;
    const size_t HD = (size_t)h.kda_heads * h.kda_hd;
    for (int il = 0; il < m->c.layers; il++) {
        const GlmLayer &W = y.layer[il];
        if (W.kda) {
            StateEntry r{StateKind::kRecurrent, il, W.S, (size_t)h.kda_hd * h.kda_hd, h.kda_heads};
            r.written = false;  // a guess reads it only
            s.e.push_back(r);
            StateEntry ring{StateKind::kRing, il, W.ring, 3 * HD, h.ring};
            ring.written = false;  // a guess's convolution writes no row
            s.e.push_back(ring);
            continue;
        }
        s.e.push_back({StateKind::kAppend, il, (float *)W.kv, (size_t)h.kv_rank / 2, m->ctx});
        s.e.push_back({StateKind::kRing, il, (float *)W.tk, (size_t)h.idx_dim / 2, h.iring});
        s.e.push_back({StateKind::kRing, il, (float *)W.tg, (size_t)h.idx_dim / 2, h.iring});
        s.e.push_back({StateKind::kAppend, il, W.gk, (size_t)h.idx_dim, m->ctx / h.kpool + 1, h.kpool});
    }
}

// The kept positions of the last forward folded into every KDA layer's committed state (before a session save).
void GlmRecipe::state_fold(stbl_model *m) {
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    for (const GlmLayer &W : s.layer)
        if (W.kda)
            stbl_glm_kda_rec(W.S, s.rec[m->rec_par] + (size_t)W.kidx * s.rec_layer, m->rec_pend, nullptr, nullptr, nullptr, 0, 0, 1,
                             h.kda_heads, h.kda_hd, m->st);
}

bool glm_res_on();                         // models/glm5_next/res_copy.cu: STBL_F12_RES is on
std::unique_ptr<Recipe> glm_res_recipe();  // models/glm5_next/res_copy.cu: GlmResRecipe
std::unique_ptr<Recipe> glm5_next_recipe() {
    if (glm_res_on()) return glm_res_recipe();
    return std::make_unique<GlmRecipe>();
}
