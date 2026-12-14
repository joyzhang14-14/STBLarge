// GLM-5.3-Flash's part of the load (core/recipe.h LoadStep): config.json through ckpt_meta.py's glm_records, the resident
// weights, the routed experts' segment table with their resident block scales, the state buffers. Not a compile unit:
// stbl/model.cu includes it inside the anonymous namespace, after models/glm5_next/recipe.cu.

const char *const kGlmPre = "model.language_model.";
int g_glm_xw = 0;  // the routed experts' input width, for ExpertOp::in_quant (one model per process)

void glm_config(stbl_model *m, const CkptMeta &g) {
    // STBL_ENT not set: the x64 copy beside the checkpoint (its path + ".entx64", with entx.manifest and no ent.manifest), else the
    // .ent copy (its path + ".ent", with ent.manifest), set in the environment before gdec_decide and the stores read it (as Hy4-flash's
    // recipe sets STBL_DIRECT_SLOT); neither: its off line (res_io.cpp, glm_res_io_ent_auto). =0 off; =1 or a directory as before.
    glm_res_io_ent_auto(&m->f);
    glm_res_io_switch_auto();  // STBL_EVICT_PHASE, STBL_HEAD_ROWS not set: on (res_io.cpp)
    m->rs = std::make_unique<GlmState>();
    m->c.rc = &glm_of(m)->c;
    Cfg &c = m->c;
    GlmCfg &h = *glm_of(c);
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.hc = g.u32("hc_mult");
    c.eps = g.f32("rms_norm_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    h.kda_heads = g.u32("linear_attn_config.num_heads");
    h.kda_hd = g.u32("linear_attn_config.head_dim");
    h.conv_kw = g.u32("linear_attn_config.short_conv_kernel_size");
    h.lower = g.f32("linear_attn_config.gate_lower_bound");
    h.heads = g.u32("num_attention_heads");
    h.q_rank = g.u32("q_lora_rank");
    h.kv_rank = g.u32("kv_lora_rank");
    h.nope = g.u32("qk_nope_head_dim");
    h.vdim = g.u32("v_head_dim");
    h.idx_heads = g.u32("index_n_heads");
    h.idx_dim = g.u32("index_head_dim");
    h.idx_topk = g.u32("index_topk");
    h.kpool = g.u32("index_kpool");
    h.idx_tail = g.u32("index_kpool_always_select_tail");
    h.dense_inter = g.u32("intermediate_size");
    h.hc_eps = g.f32("hc_eps");
    h.sinkhorn = g.u32("hc_sinkhorn_iters");
    h.mtp = g.u32("num_nextn_predict_layers");
    for (const std::string &t : g.strs("layer_types")) h.kda.push_back(t == "linear_attention");
    for (const std::string &t : g.strs("mlp_layer_types")) h.dense.push_back(t == "dense");
    if ((int)h.kda.size() < c.layers || (int)h.dense.size() < c.layers) throw std::runtime_error("GLM-5.3: short layer_types");
    h.kda.resize(c.layers), h.dense.resize(c.layers);
    for (const std::string &t : g.strs("indexer_types"))
        if (t != "full") throw std::runtime_error("GLM-5.3: shared indexer layers are not supported");
    if (g.u32("qk_rope_head_dim") != 0 || g.u32("n_shared_experts") != 1 || !g.u32("norm_topk_prob") || !g.u32("index_kpool_compress"))
        throw std::runtime_error("GLM-5.3: unexpected attention or MoE configuration");
    if (g.strs("quantization_config.weight_block_size") != std::vector<std::string>{"128", "128"} ||
        g.strs("quantization_config.activation_scheme") != std::vector<std::string>{"dynamic"})
        throw std::runtime_error("GLM-5.3: FP8 weights other than 128 x 128 blocks with dynamic activations");
    if (c.hc != 4 || h.kda_hd != 128 || h.idx_dim != 128 || h.kpool != 4 || h.conv_kw > 4 || !h.idx_tail)
        throw std::runtime_error("GLM-5.3: the kernels take hc 4, 128-wide KDA heads and index keys, pools of 4, kernels <= 4");
    if (h.kv_rank > 576 || h.heads > 64 || c.dim % 512 || c.inter % 128 || h.dense_inter % 128)
        throw std::runtime_error("GLM-5.3: attention or FFN shape");
    h.ring = h.conv_kw - 1 + kMaxPos;
    h.iring = h.kpool - 1 + kMaxPos;
    c.scratch = std::max(c.dim, h.heads * h.vdim);
    g_glm_xw = c.dim;
}

// A linear layer NAME.weight: FP8 with NAME.weight_scale_inv (F32 [ceil(rows / 128)][k / 128]) or BF16, checked [rows][k].
GLinear glm_linear(const StDir &f, const std::string &name, int rows, int k, bool fp8) {
#ifdef STBL_HIP
    // FP8B linears decode through stbl_gemv_fp8b_n (PTX FP8 tensor kernels, stubbed on HIP). Gate the
    // checkpoint here instead of at its first token. A BF16 checkpoint has no fp8 linear and loads.
    if (fp8) throw std::runtime_error(name + ": FP8B weights are not available in the HIP build (see docs/strix-halo.md)");
#endif
    const StTensor &t = need(f, name + ".weight");
    GLinear l;
    l.rows = rows, l.k = k, l.fp8 = fp8;
    if (t.dims.size() != 2 || t.dims[0] != (uint64_t)k || t.dims[1] != (uint64_t)rows || t.type != (fp8 ? DT_F8_E4M3 : DT_BF16))
        throw std::runtime_error(name + ": unexpected shape or dtype");
    l.w = upload(f, t);
    if (fp8) {
        const StTensor &s = need(f, name + ".weight_scale_inv");
        if (s.type != DT_F32 || s.dims[0] != (uint64_t)(k / 128) || s.dims[1] != (uint64_t)((rows + 127) / 128) || k % 128)
            throw std::runtime_error(name + ".weight_scale_inv: not 128 x 128 F32 block scales");
        l.ws = (float *)upload(f, s);
    }
    return l;
}

// The routed experts' segment table (core/expert_store.h): per expert three FP8 matrices, gate / up [inter][dim] and down
// [dim][inter], 8 MiB each in its shard (down, gate, up by name), and their F32 128 x 128 block scales (2 KiB each), stored in
// another stretch of the shard (up to 5 GB away). The scales stay resident (pinned host tables, 74 MB for the whole model)
// and are copied behind each matrix's codes in the slot when its first piece lands (ExpSeg::cs_*), so a piece reads codes
// only. The slot: gate | its scales | up | its scales | down | its scales, so a matrix's scales sit right after its codes
// (stbl_gemv_fp8b_cols). The reads go gate, up, down (STBL_EXPERT_EARLY: gate and up first).
uint64_t glm_expert_srcs(stbl_model *m, Layer &l, const std::string &pre, int experts, int inter, int dim) {
#ifdef STBL_HIP
    throw std::runtime_error(pre + ": FP8 experts are not available in the HIP build (see docs/strix-halo.md)");
#endif
    const StDir &f = m->f;
    ExpertLayout &xs = l.xs;
    const char *nm[3] = {"gate_proj", "up_proj", "down_proj"};
    const int rows[3] = {inter, inter, dim}, ks[3] = {dim, dim, inter};
    xs.nseg = xs.matrices = 3;
    uint64_t at = 0;
    for (int p = 0; p < 3; p++) {
        const uint64_t code = (uint64_t)rows[p] * ks[p], sc = (uint64_t)(rows[p] / 128) * (ks[p] / 128) * 4;
        xs.seg[p] = {at, code, 0, 0, (int8_t)p, at + code, (uint32_t)sc};
        xs.mat_at[p] = at;
        xs.src[p].resize(experts);
        uint8_t *tab;
        CK(cudaMallocHost(&tab, (size_t)experts * sc));
        for (int e = 0; e < experts; e++) {
            const std::string b = pre + std::to_string(e) + "." + nm[p];
            const StTensor &w = need(f, b + ".weight"), &s = need(f, b + ".weight_scale_inv");
            if (w.type != DT_F8_E4M3 || w.dims[0] != (uint64_t)ks[p] || w.dims[1] != (uint64_t)rows[p] || s.type != DT_F32 || s.nbytes != sc)
                throw std::runtime_error("unexpected expert tensor " + b);
            xs.src[p][e] = {w.shard, w.offset, 0};
            memcpy(tab + (size_t)e * sc, f.data(s), sc);
        }
        xs.cs_host[p] = tab;
        at += (code + sc + 255) / 256 * 256;
    }
    xs.slot = at;
    xs.piece_read = kPiece;
    return xs.slot;
}

// An MLA layer's attention (prefix a: "...self_attn.") and DSA k-pool indexer, and its cache buffers (the main layers' and the MTP layer's).
void glm_mla_weights(stbl_model *m, GlmLayer &y, const std::string &a) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const GlmCfg &h = glm_of(m)->c;
    const int ctx = m->ctx;
    const int qk = h.nope;
    y.q_a = glm_linear(f, a + "q_a_proj", h.q_rank, c.dim, true);
    y.q_a_norm = upload_f32(f, a + "q_a_layernorm.weight");
    y.q_b = glm_linear(f, a + "q_b_proj", h.heads * qk, h.q_rank, true);
    y.kv_a = glm_linear(f, a + "kv_a_proj_with_mqa", h.kv_rank, c.dim, true);
    y.kv_a_norm = upload_f32(f, a + "kv_a_layernorm.weight");
    y.kv_b = glm_linear(f, a + "kv_b_proj", h.heads * (h.nope + h.vdim), h.kv_rank, false);
    y.o_mla = glm_linear(f, a + "o_proj", c.dim, h.heads * h.vdim, true);
    const std::string x = a + "indexer.";
    y.wq_b = glm_linear(f, x + "wq_b", h.idx_heads * h.idx_dim, h.q_rank, false);
    y.wk = glm_linear(f, x + "wk", h.idx_dim, c.dim, false);
    y.wproj = glm_linear(f, x + "weights_proj", h.idx_heads, c.dim, false);
    {  // index_kpool_compress_gate [idx_dim][dim]: a parameter used as F.linear's weight
        const StTensor &t = need(f, x + "index_kpool_compress_gate");
        if (t.type != DT_BF16 || t.dims[0] != (uint64_t)c.dim || t.dims[1] != (uint64_t)h.idx_dim) throw std::runtime_error(x + "gate");
        y.kgate.w = upload(f, t), y.kgate.rows = h.idx_dim, y.kgate.k = c.dim;
    }
    y.k_norm_w = upload_f32(f, x + "k_norm.weight");
    y.k_norm_b = upload_f32(f, x + "k_norm.bias");
    y.ape = upload_f32(f, x + "index_kpool_compress_ape");
    y.kv = (uint16_t *)dalloc((size_t)ctx * h.kv_rank / 2);
    y.tk = (uint16_t *)dalloc((size_t)h.iring * h.idx_dim / 2);  // rings: only pooling reads them
    y.tg = (uint16_t *)dalloc((size_t)h.iring * h.idx_dim / 2);
    y.gk = dalloc(((size_t)ctx / h.kpool + 1) * h.idx_dim);
    CK(cudaMalloc(&y.picks, (size_t)kMaxPos * (h.idx_topk / h.kpool) * sizeof(int)));
}

// An MoE layer's router, shared expert and routed experts' segment table (prefix b: "...layers.N.").
void glm_moe_weights(stbl_model *m, Layer &l, GlmLayer &y, const std::string &b) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    gate_bf16(l, f, b + "mlp.gate.weight", c.experts, c.dim);  // used in fp32 (the reference's fp32 router)
    l.gate_b = upload_f32(f, b + "mlp.gate.e_score_correction_bias");
    l.bias_h = host_f32(f, b + "mlp.gate.e_score_correction_bias");
    y.sh_gate = glm_linear(f, b + "mlp.shared_experts.gate_proj", c.inter, c.dim, true);
    y.sh_up = glm_linear(f, b + "mlp.shared_experts.up_proj", c.inter, c.dim, true);
    y.sh_down = glm_linear(f, b + "mlp.shared_experts.down_proj", c.dim, c.inter, true);
    glm_expert_srcs(m, l, b + "mlp.experts.", c.experts, c.inter, c.dim);
}

// ---------------------------------------------------------------- STBL_F12_RES
// STBL_F12_RES (default: on when the directory beside the checkpoint is there; 0: off): the KDA layers' q_proj, k_proj, v_proj
// and o_proj (the matrices the converter's patterns named) resident in their wv12 form (core/wv12_format.h; stbl/f12resconv.cpp
// wrote res.bin and, last, res.manifest), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices (glm_res_gemv in
// GlmResRecipe's copies, res_copy.cu; the prefill's sub-chunks through stbl_glm_wv12_decode, res_copy_pf.cu). 1: the directory
// beside the checkpoint (its path + ".f12res"); else that directory; not set: the one beside the checkpoint if it has
// res.manifest, else off. The checks are Hy4-flash's (res_io.cpp): the manifest names this checkpoint (core/derived_store.cu's
// derived_identity), each matrix the very tensor, shard, offset and shape the load reads, every block's row records and CRC32C as
// it is read, every manifest matrix used, STBL_F12_RES_SAMPLE matrices (default 4) decoded at load and compared with the
// checkpoint's bytes; anything else stops the load (no quiet fall back to the BF16 matrices). A packed GLinear: fp8 false, w its
// dense part, ws its row records (the escapes after them); a BF16 one's ws is null.
std::vector<std::string> derived_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, const char *sw,
                                          const char *file, const char *magic, unsigned version, std::string *tag);  // core/derived_store.cu

// derived_identity for res_io.cpp (it is inside this compile unit's anonymous namespace): the manifest's own lines, returned
// straight into res_io.cpp's object.
std::vector<std::string> glm_res_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag) {
    return derived_identity(m, ckpt, dir, "STBL_F12_RES", "res.manifest", "stbl-f12res", wv12::kVersion, tag);
}

// The STBL_F12_RES directory checked against the checkpoint (its reading and checks in res_io.cpp); nullptr when the switch is off.
// Not set: the directory beside the checkpoint when it has its manifest, else off (glm_res_io_auto prints the line).
// The switch's code here builds no std::string and calls no std template of its own (its strings are res_io.cpp's; GLM_RES_CK
// for CK), so the rest of model.cu compiles as without it.
GlmResIo *glm_res_open(stbl_model *m) {
    const char *v = getenv("STBL_F12_RES");
    if (!v || !v[0]) v = glm_res_io_auto(&m->f);
    if (!v || !strcmp(v, "0")) return nullptr;
    char err[1024];
    GlmResIo *r = glm_res_io_open(v, &m->f, m, glm_res_identity, err, sizeof err);
    if (!r) glm_res_io_error(err);
    return r;
}

// name's BF16 matrix (rows x k): its wv12 form when STBL_F12_RES is on (r), else glm_linear's.
GLinear glm_res_linear(GlmResIo *r, const StDir &f, const std::string &name, int rows, int k) {
    if (!r) return glm_linear(f, name, rows, k, false);
    char err[1024];
    GlmResMat x;
    const int got = glm_res_io_find(r, &f, name.c_str(), rows, k, &x, err, sizeof err);
    if (got < 0) glm_res_io_error(err);
    if (!got) return glm_linear(f, name, rows, k, false);  // left BF16 by the converter's scope (a skip line names this very tensor)
    const void *blk = glm_res_io_read(r, &x, err, sizeof err);
    if (!blk) glm_res_io_error(err);
    void *d;
    g_uploaded += x.bytes;
    GLM_RES_CK(cudaMalloc(&d, x.bytes));
    g_up_list.emplace_back(d, x.bytes);
    GLM_RES_CK(cudaMemcpy(d, blk, x.bytes, cudaMemcpyHostToDevice));
    GLinear l;
    l.rows = rows, l.k = k, l.w = d, l.ws = (float *)((uint8_t *)d + wv12::dense_bytes(rows, k));
    return l;
}

// After the layers: every manifest matrix taken, STBL_F12_RES_SAMPLE of them read again, decoded and compared with the
// checkpoint's bytes; the log line.
void glm_res_close(stbl_model *m, GlmResIo *r) {
    if (!r) return;
    char err[1024];
    if (!glm_res_io_close(r, &m->f, err, sizeof err)) glm_res_io_error(err);
}

// The embedding, output head and norm, then every layer's weights and state.
void glm_weights(stbl_model *m) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const std::string P = kGlmPre;
    const int HD = h.kda_heads * h.kda_hd;
    const std::unique_ptr<GlmResIo, void (*)(GlmResIo *)> res(glm_res_open(m), glm_res_io_free);  // STBL_F12_RES (nullptr: off)
    embed_open(m, need(f, P + "embed_tokens.weight"));
    const StTensor &head = need(f, "lm_head.weight");
    if (head.type != DT_BF16 || head.dims[0] != (uint64_t)c.dim || head.dims[1] != (uint64_t)c.vocab) throw std::runtime_error("unexpected lm_head");
    m->head = upload(f, head);
    m->out_norm = upload_f32(f, P + "norm.weight");
    s.layer.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].rl = &s.layer[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        GlmLayer &y = s.layer[il];
        const std::string b = P + "layers." + std::to_string(il) + ".";
        y.kda = h.kda[il], y.dense = h.dense[il];
        const char *site[2] = {"hc_attn_", "hc_ffn_"};
        for (int q = 0; q < 2; q++) {
            const StTensor &fn = need(f, b + site[q] + "fn");
            if (fn.type != DT_BF16 || fn.dims[0] != (uint64_t)c.hc * c.dim || fn.dims[1] != (uint64_t)(2 + c.hc) * c.hc)
                throw std::runtime_error(b + site[q] + "fn: unexpected");
            y.hc_fn[q] = upload(f, fn);
            y.hc_scale[q] = upload_f32(f, b + site[q] + "scale");
            y.hc_base[q] = upload_f32(f, b + site[q] + "base");
        }
        y.in_norm = upload_f32(f, b + "input_layernorm.weight");
        y.post_norm = upload_f32(f, b + "post_attention_layernorm.weight");
        const std::string a = b + "self_attn.";
        if (y.kda) {
            y.kidx = s.nkda++;
            y.q = glm_res_linear(res.get(), f, a + "q_proj", HD, c.dim);
            y.k = glm_res_linear(res.get(), f, a + "k_proj", HD, c.dim);
            y.v = glm_res_linear(res.get(), f, a + "v_proj", HD, c.dim);
            y.fa = glm_linear(f, a + "f_a_proj", h.kda_hd, c.dim, false);
            y.fb = glm_linear(f, a + "f_b_proj", HD, h.kda_hd, false);
            y.ga = glm_linear(f, a + "g_a_proj", h.kda_hd, c.dim, false);
            y.gb = glm_linear(f, a + "g_b_proj", HD, h.kda_hd, false);
            y.b = glm_linear(f, a + "b_proj", h.kda_heads, c.dim, false);
            y.o = glm_res_linear(res.get(), f, a + "o_proj", c.dim, HD);
            std::vector<float> cw;  // q, k, v convolutions: the reference's conv1d over cat(q, k, v) channels
            for (const char *x : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
                const std::vector<float> v = host_f32(f, a + x + ".weight");
                if (v.size() != (size_t)HD * h.conv_kw) throw std::runtime_error(a + x + ": unexpected");
                cw.insert(cw.end(), v.begin(), v.end());
            }
            g_uploaded += cw.size() * 4;
            CK(cudaMalloc(&y.conv_w, cw.size() * 4));
            CK(cudaMemcpy(y.conv_w, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
            y.A_log = upload_f32(f, a + "A_log");
            y.dt = upload_f32(f, a + "dt_bias");
            y.o_norm = upload_f32(f, a + "o_norm.weight");
            y.S = dalloc((size_t)h.kda_heads * h.kda_hd * h.kda_hd);
            y.ring = dalloc((size_t)h.ring * 3 * HD);
        } else {
            glm_mla_weights(m, y, a);
        }
        if (y.dense) {
            y.d_gate = glm_linear(f, b + "mlp.gate_proj", h.dense_inter, c.dim, true);
            y.d_up = glm_linear(f, b + "mlp.up_proj", h.dense_inter, c.dim, true);
            y.d_down = glm_linear(f, b + "mlp.down_proj", c.dim, h.dense_inter, true);
        } else {
            glm_moe_weights(m, l, y, b);
        }
    }
    glm_res_close(m, res.get());
}

// The eviction's LRU tail at STBL_GLM_EVICT_FRAC (default 0.72) of the expert cache's slots, rounded, unless STBL_EVICT_TAIL is
// set: 3072 was measured on about 4300 FP8 slots; with the 7-bit cache's slots (x1.09) the same fraction measured +0.20% over
// 3072 and a wider tail slower. The long-output tail stays the core's (4 L E / 15; scaled with the slots it measured no better).
// STBL_GLM_EVICT_FRAC=0: the core's derived tail (L E / 15). Set over core/knobs.cu's at kLate, once the cache's slots are known.
void glm_evict_switches(stbl_model *m) {
    const char *f = getenv("STBL_GLM_EVICT_FRAC"), *t = getenv("STBL_EVICT_TAIL");
    const double frac = f && f[0] ? atof(f) : 0.72;
    if (!(frac > 0) || (t && t[0])) return;
    m->ev_tail = m->ev_tail0 = std::max(1, (int)std::lround(frac * m->ec.slots));
    fprintf(stderr, "stbl: glm5_next: EVICT_TAIL %d (%g x %d slots, unless set)\n", m->ev_tail, frac, m->ec.slots);
}

// STBL_GLM_LEAF (default 0, off; 1 on): the draft head's runner-up as a leaf of the verify forward (core/leaf.h), with this recipe's
// path state for it (attn.cu glm_leaf_mid, mtp.cu glm_leaf_adopt). It needs the draft head (the rule hangs leaves with its margins
// only: STBL_CONF_MARGIN, on by default). STBL_LEAF_T (unset: 1, the draft head's own softmax scale): the temperature's prior, which
// the request's labels move. Leaves are not hung where the leaf's position completes a k-pool group past the indexer's dense range
// (the leaf would need a pooled key of its own).
void glm_leaf_adopt(void *m, int pos0, int dep, int col, int tok);  // mtp.cu
void glm_leaf_open(stbl_model *m, GlmState &s) {
    const char *e = getenv("STBL_GLM_LEAF");
    if (!e || !e[0] || !atoi(e)) return;
    if (!m->drafter) throw std::runtime_error("glm5_next: STBL_GLM_LEAF needs the draft head (STBL_DSPARK)");
    double t0 = 1;
    if (const char *t = getenv("STBL_LEAF_T"); t && t[0]) {
        char *end = nullptr;
        t0 = strtod(t, &end);
        if (*end || !(t0 > 0) || !std::isfinite(t0)) throw std::runtime_error(std::string("glm5_next: STBL_LEAF_T=") + t + " is not a number > 0");
    }
    const GlmCfg &h = s.c;
    const size_t NP = kMaxPos, HD = (size_t)h.kda_heads * h.kda_hd;
    s.lf_x = dalloc(3 * HD), s.lf_rec = dalloc(NP * h.kda_heads * stbl_glm_kda_rec_row(h.kda_hd)), s.lf_qn = dalloc(NP * HD);
    s.lf_o = dalloc(NP * HD), s.lf_kvs = (uint16_t *)dalloc(NP * h.kv_rank / 2);
    m->leaf = stbl_leaf_new(t0, h.kpool, h.idx_topk / h.kpool, kMaxPos, glm_leaf_adopt);
    fprintf(stderr, "stbl: STBL_GLM_LEAF: 1 (the draft head's runner-up as a leaf of the verify forward; temperature prior %g)\n", t0);
}

extern const ExpertOp kGlmExpertOp;  // experts.cu
void glm_expert_gemv_p7(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                        int rows, int k);  // experts.cu
void glm_expert_batch_p7(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill.cu

void GlmRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    if (step == LoadStep::kConfig) return glm_config(m, g);  // makes the GlmState the other steps read
    if (step == LoadStep::kWeights && stbl_p7c_want() && !m->p7_xop) {  // STBL_GDEC_P7: the experts' arithmetic on 7-bit slots
        ExpertOp *o = new ExpertOp(kGlmExpertOp);
        o->gemv = glm_expert_gemv_p7, o->batch = glm_expert_batch_p7;
        m->p7_xop = o, m->p7_of = &kGlmExpertOp;
    }
    if (step == LoadStep::kFiles && stbl_p7c_layout10() && kc11_index_bytes(m)) {
        // Main layers and MTP already reference the same heap-allocated ExpertOp.
        ExpertOp *o = const_cast<ExpertOp *>(m->p7_xop);
        o->gemv = glm_expert_gemv_10, o->batch = glm_expert_batch_10;
    }
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const size_t NP = kMaxPos, HD = (size_t)h.kda_heads * h.kda_hd, H = (size_t)h.heads;
    const size_t qa_w = stbl_qa128_floats(std::max({c.dim, h.heads * h.vdim, h.dense_inter, h.q_rank}));
    switch (step) {
    case LoadStep::kWeights:
        glm_weights(m);
        break;
    case LoadStep::kStream: {  // mHC coefficients, the sublayer input, QA128 scratch
        const size_t mix = (size_t)(2 + c.hc) * c.hc;
        for (int q = 0; q < 2; q++) {
            s.pre[q] = dalloc(NP * c.hc), s.post[q] = dalloc(NP * c.hc), s.comb[q] = dalloc(NP * c.hc * c.hc);
            s.sp_pre[q] = dalloc(NP * c.hc), s.sp_post[q] = dalloc(NP * c.hc), s.sp_comb[q] = dalloc(NP * c.hc * c.hc);
        }
        s.part = dalloc(NP * mix);
        s.hcin = dalloc(NP * c.dim), s.x = dalloc(NP * c.dim);
        s.qa = dalloc(NP * qa_w), s.qa2 = dalloc(NP * qa_w);
        s.sp_res = dalloc(NP * c.hc * c.dim), s.sp_sub = dalloc(NP * c.dim);
        break;
    }
    case LoadStep::kScratch: {  // KDA, MLA and the indexer
        const int rr = stbl_glm_kda_rec_row(h.kda_hd);
        s.qkv_raw = dalloc(NP * 3 * HD), s.qkv = dalloc(NP * 3 * HD);
        s.fa = dalloc(NP * h.kda_hd), s.fb = dalloc(NP * HD), s.ga = dalloc(NP * h.kda_hd), s.gb = dalloc(NP * HD);
        s.bb = dalloc(NP * h.kda_heads);
        s.qn = dalloc(NP * HD), s.o = dalloc(NP * HD), s.on = dalloc(NP * HD);
        s.rec_layer = NP * h.kda_heads * rr;
        for (int q = 0; q < 2; q++) s.rec[q] = dalloc(std::max(1, s.nkda) * s.rec_layer);
        s.rec_guess = dalloc(s.rec_layer);
        s.mq_a = dalloc(NP * h.q_rank), s.mq_r = dalloc(NP * h.q_rank), s.mq = dalloc(NP * H * h.nope);
        s.kvl = dalloc(NP * h.kv_rank), s.kvs = (uint16_t *)dalloc(NP * h.kv_rank / 2);
        s.qab = dalloc(NP * H * h.kv_rank), s.olat = dalloc(NP * H * h.kv_rank), s.ao = dalloc(NP * H * h.vdim);
        s.lds = (size_t)h.idx_topk + h.kpool + 8;  // the most keys a position attends to: idx_topk tokens + the tail
        s.scores = dalloc(NP * H * s.lds);
        s.iq = dalloc(NP * h.idx_heads * h.idx_dim), s.iw = dalloc(NP * h.idx_heads), s.ik = dalloc(NP * h.idx_dim);
        s.ig = dalloc(NP * h.idx_dim);
        s.glds = (size_t)m->ctx / h.kpool + 8;
        s.gscore = dalloc(NP * s.glds);
        break;
    }
    case LoadStep::kLookahead:  // STBL_LENS (default on): the lens's buffers
        s.lens = true;
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) s.lens = atoi(ln) != 0;
        if (s.lens) {
            s.lens_pre = dalloc(NP * c.hc), s.lens_part = dalloc(NP * (2 + c.hc) * c.hc);
            s.lens_t0 = dalloc(NP * c.dim), s.lens_xn = dalloc(NP * c.dim);
        }
        break;
    case LoadStep::kLate:  // the dense FFN's (the shared expert's fit: inter <= dense_inter); the eviction's tail
        s.dg = dalloc(NP * std::max(h.dense_inter, c.inter)), s.du = dalloc(NP * std::max(h.dense_inter, c.inter));
        s.mid = dalloc(NP * std::max(h.dense_inter, c.inter));
        glm_evict_switches(m);
        break;
    case LoadStep::kLate2:  // STBL_GLM_LEAF: the draft head is made
        glm_leaf_open(m, s);
        break;
    default:
        break;
    }
}

// STBL_GLM_IMAGES=1 at the load (the caller will send images: serve with images on): the vision tower's weights and one encode of
// the largest image (processor_config.json image_processor.max_image_tokens merged tokens, spatial_merge_size^2 patches each) kept
// out of the expert cache, so the tower opened at the first image finds its memory. Unset or 0: nothing (a text-only load as before).
double GlmRecipe::load_reserve_gib(const stbl_model *m, const std::string &dir) const {
    const char *e = getenv("STBL_GLM_IMAGES");
    if (!e || !e[0] || !atoi(e)) return 0;
    CkptMeta g;
    g.add_json(dir + "/processor_config.json", "image_processor", "p.");
    g.add_json(dir + "/config.json", "vision_config", "v.");
    const long patches = (long)g.u32("p.max_image_tokens") * g.u32("v.spatial_merge_size") * g.u32("v.spatial_merge_size");
    long long need[2] = {0, 0};
    char err[512] = {0};
    if (stbl_gv_need_bytes(dir.c_str(), patches, need, err, (int)sizeof err))
        throw std::runtime_error(std::string("STBL_GLM_IMAGES: ") + err);
    return (double)(need[0] + need[1]) / (double)(1LL << 30);
}
