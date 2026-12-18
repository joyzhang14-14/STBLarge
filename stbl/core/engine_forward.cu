// split_engine.py: stbl/model.cu lines 4424-4556, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Positions pos .. pos + n - 1 with tokens[0..n): logits_out (if given) gets [n][vocab], next[j] the
// greedy token after position j.
void forward(stbl_model *m, const int *tokens, int n, float *logits_out, int *next) {
    const Cfg &c = m->c;
    Recipe &r = *m->recipe;
    if (n < 1 || n > kMaxPos) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= c.vocab) throw std::runtime_error("token out of range");
    if (m->timing == 2) m->tev_n = 0, mark(m, T_HC);
    trace_ev(m, 'F', n, m->pos);
    if (m->drafter) m->drafter->flush(m);  // the previous forward's kept positions, before the drafter's inputs are overwritten
    m->batch_pos0 = m->pos, m->batch_n = n;
    m->undo.clear(), m->undo_used = 0;
    // a forward that threw left the recipe's host history (Engram) ahead of m->pos: cut it back before this one appends
    r.quiesce(m);
    if (m->state.hist && m->state.hist->size() > (size_t)m->pos) m->state.hist->resize(m->pos);
    r.begin(m, tokens, n);
    if (m->test_throw > 0 && --m->test_throw == 0) throw std::runtime_error("STBL_TEST_THROW: injected failure after the recipe's begin");
    const size_t H = (size_t)c.hc * c.dim;
    m->graph_now = m->graphs && !m->timing && !m->dump_attn;
    m->fuse_xq = (m->fuse & 2) && c.dim % 256 == 0;
    #ifndef STBL_HIP  // graphs stay off on HIP; the stream write is the graph path's position stamp
        if (m->graph_now) CU(cuStreamWriteValue32((CUstream)m->st, m->d_pos, (uint32_t)m->pos, CU_STREAM_WRITE_VALUE_DEFAULT));
#endif
    auto run_front = [&](int il) {
        r.layer_input(m, il, n);
        if (m->drafter) m->drafter->layer_input(m, il, n);
        block_front(m, il, n);
    };
    run_front(0);
    r.begin_late(m, n);
    const bool dump_first = m->dump && r.dump_before_input();  // STBL_DUMP: the stream after layer il, before or after il + 1's input
    for (int il = 0; il < c.layers; il++) {
        block_back(m, il, n);
        if (m->dump && n == 1 && dump_first) {
            std::vector<float> h = to_host(m, m->h, (int)H);
            fwrite(h.data(), 4, h.size(), m->dump);
        }
        if (il + 1 < c.layers) run_front(il + 1);
        if (m->dump && n == 1 && !dump_first) {
            std::vector<float> h = to_host(m, m->h, (int)H);
            fwrite(h.data(), 4, h.size(), m->dump);
        }
    }
    m->graph_now = false;
    m->fuse_xq = false;
    mark(m, T_HEAD);
    r.final_hidden(m, n);
    if (m->drafter) m->drafter->on_final_hidden(m, n);
    const bool screen = m->head_screen == 2 || (m->head_screen == 1 && !logits_out);
    int hs[kMaxPos][4];
    bool full = !screen;
    if (screen) {  // STBL_HEAD_SCREEN
        if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, m->xn, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, m->xn, c.vocab, c.dim, n, kScreenCap, m->hs_scr, m->st);
        CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof(int) * 4 * n, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));  // also completes the stream (one_hot)
        for (int j = 0; j < n; j++) {
            m->hs_counts.push_back(hs[j][1]);
            if (hs[j][1] < 1 || hs[j][1] > kScreenCap) full = true;
        }
        if (full) m->hs_fallback++;
        m->hs_fwd++;
        if (m->head_screen == 2) full = true;
        if (m->hd_main) {  // STBL_HEAD_DUMP: {pos, n, (row, count) [kMaxPos]}, xn [n][dim]
            int hdr[2 + 2 * kMaxPos] = {m->pos, n};
            for (int j = 0; j < n; j++) hdr[2 + 2 * j] = hs[j][0], hdr[3 + 2 * j] = hs[j][1];
            const std::vector<float> x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 2 + 2 * kMaxPos, m->hd_main);
            fwrite(x.data(), 4, x.size(), m->hd_main);
            fflush(m->hd_main);
        }
    }
    std::vector<float> lg;
    if (full) {
        stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        lg = to_host(m, m->logits, n * c.vocab);  // also completes the stream (one_hot)
    }
    mark(m, T_HC);
    if (m->timing == 2) {
        CK(cudaEventSynchronize(m->tev[m->tev_n - 1]));
        for (size_t i = 0; i + 1 < m->tev_n; i++) {
            float ms;
            CK(cudaEventElapsedTime(&ms, m->tev[i], m->tev[i + 1]));
            m->tsum[m->tev_cat[i]] += ms / 1000;
        }
        m->tev_n = 0;
    }
    if (m->cost_ready && n > 1) {
        for (int j = 0; j < n; j++) fprintf(m->costlog, "%d %d %.3f %d\n", j, n, m->cost_pred[j], m->cost_act[j]);
        m->cost_ready = false;
    }
    m->pos += n;
    if (m->state.recurrent) m->rec_par ^= 1, m->rec_pend = n;  // kRecurrent: this forward's positions recorded, not yet folded
    if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
    m->top1_n = screen && m->head_screen == 1 ? n : -1;
    for (int j = 0; j < n; j++) {
        if (!full) {
            next[j] = hs[j][0];
            memcpy(&m->top1[j], &hs[j][2], 4);
            continue;
        }
        const float *row = lg.data() + (size_t)j * c.vocab;
        next[j] = (int)(std::max_element(row, row + c.vocab) - row);
        if (!screen) continue;
        if (m->head_screen == 1) m->top1[j] = row[next[j]];
        else if (hs[j][1] >= 1 && hs[j][1] <= kScreenCap && (hs[j][0] != next[j] || memcmp(&row[next[j]], &hs[j][2], 4))) m->hs_bad++;
    }
}
