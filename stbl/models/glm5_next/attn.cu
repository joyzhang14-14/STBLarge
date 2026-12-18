// GLM-5.3-Flash's attention (models/glm5_next/recipe.cu), in three steps so that the position-independent ones run in CUDA graph
// segments (front parts 0 and 2) and only the middle (part 1) as plain launches:
//   KDA (Glm5NextTextLinearAttention): q / k / v, the forget gate's f_a / f_b, the output gate's g_a / g_b and b_proj (BF16) |
//     the short convolution (its input ring), the per-head l2 norms and gates, the recurrence (kRecurrent, deferred commit:
//     the last forward's kept positions folded first, this forward's recorded) | the gated RMSNorm and o_proj.
//   MLA (Glm5NextTextAttention, NoPE) with its DSA k-pool indexer (Glm5NextTextIndexer): q_a / kv_a / q_b (FP8), the norms, the
//     absorbed query, the indexer's queries, keys, head weights and gate scores | the index keys into their rings, the groups the
//     forward completes pooled, the picks of positions past idx_topk keys, the absorbed attention (Hy4-flash's kernels without
//     sink and gate), the latent rows into the cache | the value up-projection and o_proj (FP8).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after models/glm5_next/recipe.cu.

void glm_attn_pre(stbl_model *m, const GlmLayer &W, const float *x, int n) {
#ifdef STBL_HIP
    throw std::runtime_error("glm_attn_pre: FP8 attention quantization is not available in the HIP build (see docs/strix-halo.md)");
#endif
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    if (W.kda) {
        const size_t HD = (size_t)h.kda_heads * h.kda_hd;
        glm_gemv(m, W.q, s.qkv_raw, x, c.dim, n, nullptr);
        glm_gemv(m, W.k, s.qkv_raw + n * HD, x, c.dim, n, nullptr);
        glm_gemv(m, W.v, s.qkv_raw + 2 * n * HD, x, c.dim, n, nullptr);
        glm_gemv(m, W.fa, s.fa, x, c.dim, n, nullptr);
        glm_gemv(m, W.fb, s.fb, s.fa, h.kda_hd, n, nullptr);
        glm_gemv(m, W.ga, s.ga, x, c.dim, n, nullptr);
        glm_gemv(m, W.gb, s.gb, s.ga, h.kda_hd, n, nullptr);
        glm_gemv(m, W.b, s.bb, x, c.dim, n, nullptr);
        return;
    }
    const size_t qs = stbl_qa128_floats(c.dim);
    stbl_act_quant_b128(s.qa, qs, x, c.dim, c.dim, n, m->st);
    glm_gemv(m, W.q_a, s.mq_a, nullptr, 0, n, nullptr, s.qa, qs);
    glm_gemv(m, W.kv_a, s.kvl, nullptr, 0, n, nullptr, s.qa, qs);
    stbl_hy_rms_norm(s.mq_r, h.q_rank, s.mq_a, h.q_rank, W.q_a_norm, n, h.q_rank, c.eps, m->st);
    stbl_hy_rms_norm(s.kvl, h.kv_rank, s.kvl, h.kv_rank, W.kv_a_norm, n, h.kv_rank, c.eps, m->st);
    glm_gemv(m, W.q_b, s.mq, s.mq_r, h.q_rank, n, s.qa2);
    stbl_hy_q_absorb(s.qab, s.mq, W.kv_b.w, n, h.heads, h.nope, 0, h.vdim, h.kv_rank, m->st);
    glm_gemv(m, W.wq_b, s.iq, s.mq_r, h.q_rank, n, nullptr);
    glm_gemv(m, W.wk, s.ik, x, c.dim, n, nullptr);
    glm_gemv(m, W.wproj, s.iw, x, c.dim, n, nullptr);
    stbl_hy_scale(s.iw, (float)pow((double)h.idx_heads, -0.5), n * h.idx_heads, m->st);  // .float() * n_heads ** -0.5
    glm_gemv(m, W.kgate, s.ig, x, c.dim, n, nullptr);
}

// STBL_GLM_LEAF (core/leaf.h): this forward's leaf (column L = n - 1, at position q = pos0 + d on the path of columns 0 .. d - 1) run
// again on its own path, after the layer's middle ran it as column L. No column of the drafts reads column L's rows, so theirs stay
// as they are; the rows the leaf leaves in the caches sit at column L's (mtp.cu glm_leaf_adopt puts them in place when it is kept).
// KDA: the convolution at q from the ring (the middle wrote the drafts' inputs there; it holds kw - 1 + kMaxPos rows), the record
// into column L's, the recurrence from the committed state over the records of columns 0 .. d - 1 and L (the middle folded the
// pending positions into it). MLA: the indexer's picks for q and its attention over its path's latent rows (this forward's 0 ..
// d - 1, then L's). The same kernels, one position each. Not the draft head's layer (its rows are its own).
void glm_leaf_mid(stbl_model *m, GlmLayer &W, int n, int pos0) {
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const int L = s.lf_col, d = s.lf_dep, q = pos0 + d;
    if (L != n - 1 || d < 1 || d >= L || &W < s.layer.data() || &W >= s.layer.data() + s.layer.size()) return;
    constexpr cudaMemcpyKind D2D = cudaMemcpyDeviceToDevice;
    if (W.kda) {
        const size_t HD = (size_t)h.kda_heads * h.kda_hd, R = (size_t)h.kda_heads * stbl_glm_kda_rec_row(h.kda_hd);
        CK(cudaMemcpy2DAsync(s.lf_x, HD * 4, s.qkv_raw + L * HD, (size_t)n * HD * 4, HD * 4, 3, D2D, m->st));  // [3][1][HD]
        stbl_glm_kda_conv(s.qkv + L * 3 * HD, W.ring, s.lf_x, W.conv_w, 3 * (int)HD, h.conv_kw, 1, q, h.ring, 0, m->st);
        float *rec_new = s.rec[m->rec_par ^ 1] + (size_t)W.kidx * s.rec_layer;
        stbl_glm_kda_prep(rec_new + L * R, s.qn + L * HD, s.qkv + L * 3 * HD, s.fb + L * HD, s.bb + (size_t)L * h.kda_heads, W.A_log, W.dt,
                          h.lower, h.kda_heads, h.kda_hd, 1, m->st);
        CK(cudaMemcpyAsync(s.lf_rec, rec_new, d * R * 4, D2D, m->st));
        CK(cudaMemcpyAsync(s.lf_rec + d * R, rec_new + L * R, R * 4, D2D, m->st));
        CK(cudaMemcpyAsync(s.lf_qn, s.qn, d * HD * 4, D2D, m->st));
        CK(cudaMemcpyAsync(s.lf_qn + d * HD, s.qn + L * HD, HD * 4, D2D, m->st));
        stbl_glm_kda_rec(W.S, nullptr, 0, s.lf_rec, s.lf_qn, s.lf_o, d + 1, 0, 0, h.kda_heads, h.kda_hd, m->st);
        CK(cudaMemcpyAsync(s.o + L * HD, s.lf_o + d * HD, HD * 4, D2D, m->st));
        return;
    }
    const int D = h.idx_dim, per = h.idx_topk / h.kpool, H = h.heads, cnt = (q + 1) / h.kpool, ns = cnt > per ? cnt : 0;
    W.picked[L] = ns > 0;
    HyKeys K = {};
    if (ns) {
        int nsv[1] = {ns};
        stbl_group_score_s(s.gscore + L * s.glds, s.glds, s.iq + (size_t)L * h.idx_heads * D, s.iw + (size_t)L * h.idx_heads, W.gk, nsv, ns,
                           1, h.idx_heads, (float)pow((double)D, -0.5), m->st);
        stbl_index_topk(W.picks + (size_t)L * per, s.gscore + L * s.glds, ns, per, 0, m->st);
        K.ng[0] = per, K.grp[0] = W.picks + (size_t)L * per, K.own[0] = cnt * h.kpool, K.nk[0] = per * h.kpool + (q + 1) % h.kpool;
    } else {
        K.nk[0] = q + 1;
    }
    const size_t kr = h.kv_rank;
    CK(cudaMemcpyAsync(s.lf_kvs, s.kvs, d * kr * 2, D2D, m->st));
    CK(cudaMemcpyAsync(s.lf_kvs + d * kr, s.kvs + L * kr, kr * 2, D2D, m->st));
    float *S = s.scores + (size_t)L * H * s.lds;
    stbl_hy_attn_scores(S, s.lds, s.qab + (size_t)L * H * kr, W.kv, 0, s.lf_kvs, pos0, &K, 1, H, h.kv_rank, 0, 1.f / sqrtf((float)h.nope), m->st);
    stbl_hy_attn_softmax(S, s.lds, nullptr, &K, 1, H, m->st);
    stbl_hy_attn_value(s.olat + (size_t)L * H * kr, S, s.lds, W.kv, 0, s.lf_kvs, pos0, &K, 1, H, h.kv_rank, 0, m->st);
}

// Layer W's middle for positions pos0 .. pos0 + n - 1. guess (the stall-time guess): KDA reads its state and ring only (the
// pending positions folded in registers, its records into scratch); MLA writes as a forward does (the caller saved the rows).
// A leaf (STBL_GLM_LEAF) of a forward: glm_leaf_mid after it.
void glm_attn_mid(stbl_model *m, GlmLayer &W, int n, int pos0, bool guess) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    if (W.kda) {
        const int HD = h.kda_heads * h.kda_hd;
        stbl_glm_kda_conv(s.qkv, W.ring, s.qkv_raw, W.conv_w, 3 * HD, h.conv_kw, n, pos0, h.ring, !guess, m->st);
        float *rec_new = guess ? s.rec_guess : s.rec[m->rec_par ^ 1] + (size_t)W.kidx * s.rec_layer;
        const float *rec_old = s.rec[m->rec_par] + (size_t)W.kidx * s.rec_layer;
        stbl_glm_kda_prep(rec_new, s.qn, s.qkv, s.fb, s.bb, W.A_log, W.dt, h.lower, h.kda_heads, h.kda_hd, n, m->st);
        stbl_glm_kda_rec(W.S, rec_old, m->rec_pend, rec_new, s.qn, s.o, n, 0, !guess, h.kda_heads, h.kda_hd, m->st);
        if (s.lf_col >= 0 && !guess) glm_leaf_mid(m, W, n, pos0);
        return;
    }
    (void)c;
    const int D = h.idx_dim, per = h.idx_topk / h.kpool;
    stbl_hy_to_bf16(s.kvs, s.kvl, n * h.kv_rank, m->st);
    for (int j = 0; j < n; j++) {  // the index keys (LayerNorm with bias) and gate scores, BF16, into their rings
        const int row = (pos0 + j) % h.iring;
        stbl_glm_layer_norm16(W.tk + (size_t)row * D, D, s.ik + (size_t)j * D, D, W.k_norm_w, W.k_norm_b, 1, D, 1e-6f, m->st);
        stbl_hy_to_bf16(W.tg + (size_t)row * D, s.ig + (size_t)j * D, D, m->st);
    }
    const int g0 = pos0 / h.kpool, g1 = (pos0 + n) / h.kpool;  // groups whose last position is in this forward
    stbl_glm_pool4(W.gk, W.tk, W.tg, W.ape, g0, g1 - g0, D, h.iring, m->st);
    int ns[kMaxPos] = {}, most = 0;
    for (int j = 0; j < n; j++) {  // a position picks once its complete visible groups outnumber idx_topk / kpool
        const int cnt = (pos0 + j + 1) / h.kpool;
        ns[j] = cnt > per ? cnt : 0;
        most = std::max(most, ns[j]);
        W.picked[j] = ns[j] > 0;
    }
    if (most) {
        stbl_group_score_s(s.gscore, s.glds, s.iq, s.iw, W.gk, ns, most, n, h.idx_heads, (float)pow((double)D, -0.5), m->st);
        for (int j = 0; j < n; j++)
            if (ns[j]) stbl_index_topk(W.picks + (size_t)j * per, s.gscore + (size_t)j * s.glds, ns[j], per, 0, m->st);
    }
    HyKeys K = {};
    for (int j = 0; j < n; j++) {  // up to idx_topk / kpool groups: every key up to q (the same keys, in the same order)
        const int q = pos0 + j, cnt = (q + 1) / h.kpool;
        K.grp[j] = nullptr, K.ng[j] = 0, K.own[j] = 0, K.lo[j] = 0;
        if (!W.picked[j]) {
            K.nk[j] = q + 1;
        } else {
            K.ng[j] = per, K.grp[j] = W.picks + (size_t)j * per;
            K.own[j] = cnt * h.kpool;
            K.nk[j] = per * h.kpool + (q + 1) % h.kpool;
        }
        if ((size_t)K.nk[j] > s.lds) throw std::runtime_error("glm5_next: attention keys past the score buffer");
    }
    stbl_hy_attn_scores(s.scores, s.lds, s.qab, W.kv, 0, s.kvs, pos0, &K, n, h.heads, h.kv_rank, 0, 1.f / sqrtf((float)h.nope), m->st);
    stbl_hy_attn_softmax(s.scores, s.lds, nullptr, &K, n, h.heads, m->st);
    stbl_hy_attn_value(s.olat, s.scores, s.lds, W.kv, 0, s.kvs, pos0, &K, n, h.heads, h.kv_rank, 0, m->st);
    CK(cudaMemcpyAsync(W.kv + (size_t)pos0 * h.kv_rank, s.kvs, (size_t)n * h.kv_rank * 2, cudaMemcpyDeviceToDevice, m->st));
    if (s.lf_col >= 0 && !guess) glm_leaf_mid(m, W, n, pos0);
}

void glm_attn_post(stbl_model *m, const GlmLayer &W, int n, float *out) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    if (W.kda) {
        const int HD = h.kda_heads * h.kda_hd;
        stbl_glm_gated_norm(s.on, s.o, s.gb, W.o_norm, h.kda_heads, h.kda_hd, c.eps, n, m->st);
        glm_gemv(m, W.o, out, s.on, HD, n, nullptr);
        return;
    }
    stbl_hy_attn_vup_gate(s.ao, s.olat, W.kv_b.w, nullptr, n, h.heads, h.nope, h.vdim, h.kv_rank, m->st);
    glm_gemv(m, W.o_mla, out, s.ao, (size_t)h.heads * h.vdim, n, s.qa2);
}
