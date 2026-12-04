// DeepSeek-V4.1's part of the load (core/recipe.h LoadStep; core/engine_load.cu calls DsRecipe::load at each step). Its
// buffers are spread over the steps so that each keeps its place in the allocation order of the load before the recipe
// split (a host-only check compares the order and the sizes). Not a compile unit: stbl/model.cu includes
// it inside the anonymous namespace, after models/deepseek_v41/recipe.cu.

bool ds_is_prime(uint64_t x) {
    if (x < 2) return false;
    for (uint64_t d = 2; d * d <= x; d++)
        if (x % d == 0) return false;
    return true;
}

// DeepSeek-V4.1's records after config.json's (core: CkptMeta::open): compress_ratios cut to num_hidden_layers (the main
// layers'), and the Engram layout (ckpt_meta.py --write makes it with the checkpoint's inference/engram.py): STBL_ENGRAM_META,
// else meta/<the first 16 hex digits of tokenizer.json's sha256>.engram next to this library. Its config numbers must be
// config.json's, and what can be recomputed here is.
void DsRecipe::meta(CkptMeta &g, const std::string &dir) const {
    if (auto it = g.kv.find("compress_ratios"); it != g.kv.end())
        it->second.resize(std::min<size_t>(it->second.size(), g.u32("num_hidden_layers")));
    const std::string sha = sha256_hex(slurp(dir + "/tokenizer.json"));
    std::string path;
    if (const char *e = getenv("STBL_ENGRAM_META"); e && e[0]) path = e;
    else path = lib_dir() + "/meta/" + sha.substr(0, 16) + ".engram";
    if (FILE *f = fopen(path.c_str(), "rb")) fclose(f);
    else
        throw std::runtime_error("no Engram layout for this checkpoint's tokenizer.json (sha256 " + sha + "): " + path +
                                 " is missing. Make it with: python stbl/ckpt_meta.py " + dir +
                                 " --write (needs pip install -e \".[dev]\")");
    const std::vector<uint8_t> raw = slurp(path);
    CkptMeta em;  // the file's records
    std::istringstream in(std::string(raw.begin(), raw.end()));
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key) || key[0] == '#') continue;
        std::vector<std::string> &x = em.kv[key];
        for (std::string t; ls >> t;) x.push_back(t);
    }
    if (em.kv["tokenizer.sha256"] != std::vector<std::string>{sha})
        throw std::runtime_error(path + " was made from another tokenizer.json (this one's sha256 is " + sha + ")");
    const auto file_uints = [&](const std::string &key) {
        if (!em.kv.count(key)) throw std::runtime_error(path + ": missing " + key);
        return em.uints(key);
    };
    for (const char *key : {"vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id", "engram_layer_ids",
                            "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_num_embeddings"})
        if (file_uints(key) != g.uints(key)) throw std::runtime_error(path + ": " + key + " differs from config.json");
    for (const char *key : {"engram.layer_ids", "engram.primes", "engram.multipliers", "engram.pad_id", "engram.token_map"}) {
        file_uints(key);
        g.kv[key] = em.kv[key];
    }
    // token_map: one compressed id per token, numbered in order of first appearance (build_compressed_token_map)
    const std::vector<uint64_t> tm = g.uints("engram.token_map");
    uint64_t next = 0;
    for (uint64_t x : tm) {
        if (x > next) throw std::runtime_error(path + ": token_map is not numbered in order of first appearance");
        next += x == next;
    }
    if (tm.size() != g.u32("vocab_size") || next != g.u32("engram_compressed_vocab_size") ||
        g.u32("engram.pad_id") != tm.at(g.u32("engram_pad_token_id")))
        throw std::runtime_error(path + ": token_map does not fit config.json");
    // primes: EngramLayout.from_args, each the smallest prime above engram_vocab_size - 1 not handed out yet
    const std::vector<uint64_t> layers = g.uints("engram_layer_ids"), sizes = g.uints("engram_num_embeddings");
    if (g.uints("engram.layer_ids") != layers || sizes.size() != layers.size())
        throw std::runtime_error(path + ": engram layers differ from config.json");
    const uint64_t ngram = g.u32("engram_max_ngram_size"), heads = g.u32("engram_n_heads");
    std::unordered_map<uint64_t, bool> seen;
    std::vector<uint64_t> primes;
    for (size_t l = 0; l < layers.size(); l++) {
        uint64_t sum = 0;
        for (uint64_t n = 0; n + 1 < ngram; n++) {
            uint64_t cur = g.u32("engram_vocab_size") - 1;
            for (uint64_t h = 0; h < heads; h++) {
                do cur++;
                while (!ds_is_prime(cur) || seen.count(cur));
                seen[cur] = true, primes.push_back(cur), sum += cur;
            }
        }
        if (sum != sizes[l]) throw std::runtime_error("config: engram_num_embeddings differs from the hash bucket layout");
    }
    if (primes != g.uints("engram.primes")) throw std::runtime_error(path + ": primes differ from the hash bucket layout");
    // multipliers (compute_hash_multipliers): per layer and lookback, odd, below 2 * max(1, int64 max // vocab // 2)
    const std::vector<uint64_t> mult = g.uints("engram.multipliers");
    const uint64_t bound = std::max<uint64_t>(1, (uint64_t)INT64_MAX / next / 2);
    if (mult.size() != layers.size() * ngram) throw std::runtime_error(path + ": wrong number of multipliers");
    for (uint64_t x : mult)
        if (x % 2 == 0 || x >= 2 * bound) throw std::runtime_error(path + ": multiplier out of range");
}

// config.json (CkptMeta's records): the core's fields of Cfg and DsCfg.
void ds_config(stbl_model *m, const CkptMeta &g) {
    m->rs = std::make_unique<DsState>();  // value-initialized (zeroed), as stbl_open's new stbl_model()
    m->c.rc = &ds_of(m)->c;
    Cfg &c = m->c;
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    ds_of(c)->heads = g.u32("num_attention_heads");
    ds_of(c)->head_dim = g.u32("head_dim");
    ds_of(c)->rope = g.u32("qk_rope_head_dim");
    ds_of(c)->q_rank = g.u32("q_lora_rank");
    ds_of(c)->o_rank = g.u32("o_lora_rank");
    ds_of(c)->o_groups = g.u32("o_groups");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    ds_of(c)->window = g.u32("sliding_window");
    ds_of(c)->ih = g.u32("index_n_heads");
    ds_of(c)->idim = g.u32("index_head_dim");
    ds_of(c)->index_topk = g.u32("index_topk");
    ds_of(c)->cand_layer = (int)g.u32("candidate_source_layer_id");
    ds_of(c)->cand_blocks = g.u32("candidate_topk_blocks");
    ds_of(c)->cand_block = g.u32("candidate_block_size");
    c.hc = g.u32("hc_mult");
    ds_of(c)->sinkhorn = g.u32("hc_sinkhorn_iters");
    c.eps = g.f32("rms_norm_eps");
    ds_of(c)->hc_eps = g.f32("hc_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    c.scratch = ds_of(c)->heads * ds_of(c)->head_dim;  // the attention's q and o rows
    for (uint64_t v : g.uints("compress_ratios")) ds_of(c)->ratio.push_back((int)v);
    for (uint64_t v : g.uints("kv_source_layer_ids")) ds_of(c)->kv_source.push_back((int)v);
    for (uint64_t v : g.uints("index_source_layer_ids")) ds_of(c)->index_source.push_back((int)v);
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
}

// The rope tables, the Engram layout, the token embedding, the output head and norm, then every layer's weights (mHC,
// attention, compressor and indexer, router, shared expert, the routed experts' segment table, Engram) and state buffers
// (m->L has its c.layers entries).
void ds_weights(stbl_model *m, const CkptMeta &g) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const int ctx = m->ctx;
    ds_of(m)->rope_plain = rope_table(ds_of(c)->rope, ctx, 0, g.u32("rope_theta"), 1, 0, 0);
    ds_of(m)->rope_comp = rope_table(ds_of(c)->rope, ctx, g.f32("rope_scaling.original_max_position_embeddings"),
                              g.u32("compress_rope_theta"), g.f32("rope_scaling.factor"),
                              g.f32("rope_scaling.beta_fast"), g.f32("rope_scaling.beta_slow"));

    for (uint64_t v : g.uints("engram.layer_ids")) ds_of(m)->eng_layers.push_back((int)v);
    ds_of(m)->token_map = g.uints("engram.token_map");
    ds_of(m)->primes = g.uints("engram.primes");
    ds_of(m)->mult = g.uints("engram.multipliers");
    ds_of(m)->eng_pad = g.u32("engram.pad_id");
    ds_of(m)->eng_ngram = (int)(ds_of(m)->mult.size() / ds_of(m)->eng_layers.size());
    ds_of(m)->eng_heads = (int)(ds_of(m)->primes.size() / ds_of(m)->eng_layers.size() / (ds_of(m)->eng_ngram - 1));

    embed_open(m, need(f, "embed.weight"));
    const StTensor &head = need(f, "head.weight");
    if (head.type != DT_BF16 || head.dims[0] != (uint64_t)c.dim || head.dims[1] != (uint64_t)c.vocab) throw std::runtime_error("unexpected head.weight: the core reads the output head as BF16 [vocab][dim]");
    m->head = upload(f, head);
    m->out_norm = upload_f32(f, "norm.weight");
    ds_of(m)->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].rl = &ds_of(m)->layer_ds[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        const std::string b = "layers." + std::to_string(il) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int s = 0; s < 2; s++) {
            ds_of(l)->hc_fn[s] = upload_f32(f, b + "hc_" + site[s] + "_fn");
            ds_of(l)->hc_scale[s] = upload_f32(f, b + "hc_" + site[s] + "_scale");
            ds_of(l)->hc_base[s] = upload_f32(f, b + "hc_" + site[s] + "_base");
            ds_of(l)->norm[s] = upload_f32(f, b + site[s] + "_norm.weight");
        }
        ds_of(l)->sinks = upload_f32(f, b + "attn.attn_sink");
        ds_of(l)->q_norm = upload_f32(f, b + "attn.q_norm.weight");
        ds_of(l)->kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        ds_of(l)->wq_a = load_linear(f, b + "attn.wq_a");
        ds_of(l)->wq_b = load_linear(f, b + "attn.wq_b");
        ds_of(l)->wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        ds_of(l)->wo_b = load_linear(f, b + "attn.wo_b");
        ds_of(l)->kv_source = std::find(ds_of(c)->kv_source.begin(), ds_of(c)->kv_source.end(), il) != ds_of(c)->kv_source.end();
        ds_of(l)->index_source = std::find(ds_of(c)->index_source.begin(), ds_of(c)->index_source.end(), il) != ds_of(c)->index_source.end();
        const int ratio = ds_of(c)->ratio[il];
        if (ds_of(l)->kv_source) {
            ds_of(l)->comp_wkv = load_linear(f, b + "attn.compressor.wkv");
            ds_of(l)->comp_norm = upload_f32(f, b + "attn.compressor.norm.weight");
            ds_of(l)->idx_wk = load_linear(f, b + "attn.indexer.wk");
            ds_of(l)->idx_k_norm = upload_f32(f, b + "attn.indexer.k_norm.weight");
            if (ratio > 1) {
                ds_of(l)->comp_gate = load_linear(f, b + "attn.compressor.wgate");
                ds_of(l)->comp_state_kv = dalloc((size_t)ratio * ds_of(c)->head_dim);
                ds_of(l)->comp_state_sc = dalloc((size_t)ratio * ds_of(c)->head_dim);
                std::vector<float> ninf((size_t)ratio * ds_of(c)->head_dim, -INFINITY);
                CK(cudaMemcpy(ds_of(l)->comp_state_sc, ninf.data(), ninf.size() * 4, cudaMemcpyHostToDevice));
            }
            ds_of(l)->comp_kv = dalloc((size_t)(ctx / ratio + 1) * ds_of(c)->head_dim);
            ds_of(l)->idx_k = dalloc((size_t)(ctx / ratio + 1) * ds_of(c)->idim);
        }
        if (ds_of(l)->index_source) {
            ds_of(l)->idx_wq_b = load_linear(f, b + "attn.indexer.wq_b");
            ds_of(l)->idx_proj = load_linear(f, b + "attn.indexer.weights_proj");
        }
        gate_bf16(l, f, b + "ffn.gate.weight", c.experts, c.dim);
        l.gate_b = upload_f32(f, b + "ffn.gate.bias");
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(f, l, "layers." + std::to_string(il) + ".", c.experts);
        auto eit = std::find(ds_of(m)->eng_layers.begin(), ds_of(m)->eng_layers.end(), il);
        if (eit != ds_of(m)->eng_layers.end()) {
            ds_of(l)->engram = (int)(eit - ds_of(m)->eng_layers.begin());
            ds_of(l)->eng_kv = load_linear(f, b + "engram.wkv");
            ds_of(l)->eng_q = upload_f32(f, b + "engram.q_weight");
            ds_of(l)->eng_k = upload_f32(f, b + "engram.k_weight");
            const StTensor &ew = need(f, b + "engram.embed.weight"), &es = need(f, b + "engram.embed.scale");
            if (ew.type != DT_F8_E4M3 || es.type != DT_F8_E8M0 || ew.dims[0] != 256 || es.dims[0] != 8 ||
                ew.dims[1] != es.dims[1])
                throw std::runtime_error("unexpected Engram table in layer " + std::to_string(il));
            RowTable &t = ds_of(l)->eng_rows;  // 256 bytes of E4M3 values and 8 of E8M0 scales per row
            t.off[0] = ew.offset, t.off[1] = es.offset, t.bytes[0] = 256, t.bytes[1] = 8;
            t.fd[0] = f.fd[ew.shard], t.fd[1] = f.fd[es.shard];
            t.shard[0] = (int)ew.shard, t.shard[1] = (int)es.shard;
        }
        ds_of(l)->win_kv = dalloc((size_t)ds_of(c)->window * ds_of(c)->head_dim);
    }
}

// The eviction's LRU tail at STBL_DS_EVICT_FRAC (default 0.5) of the expert cache's slots, rounded, and the long-output tail the same
// (the core's switch after 1024 positions then only moves the half-life to 256): evx-ds3 11-28, six samples, +1.00% on average over
// the core's L E / 15 (tail 1024, long tail 4096), none slower. Each unless STBL_EVICT_TAIL / STBL_EVICT_LONG is set;
// STBL_DS_EVICT_FRAC=0: the core's derived values. Set over them (core/knobs.cu) at kLate, once the cache's slots are known.
void ds_evict_switches(stbl_model *m) {
    const char *f = getenv("STBL_DS_EVICT_FRAC"), *t = getenv("STBL_EVICT_TAIL"), *lg = getenv("STBL_EVICT_LONG");
    const double frac = f && f[0] ? atof(f) : 0.5;
    if (!(frac > 0)) return;
    const int tail = std::max(1, (int)std::lround(frac * m->ec.slots));
    if (!t || !t[0]) m->ev_tail = m->ev_tail0 = tail;
    if (m->ev_tail > 0 && (!lg || !lg[0])) m->ev_long_tail = tail;
    fprintf(stderr, "stbl: deepseek_v41: EVICT_TAIL %d, EVICT_LONG tail %d (%g x %d slots, each unless set)\n", m->ev_tail,
            m->ev_long_tail, frac, m->ec.slots);
    if (m->ev_tail > 0 && m->ev_long > 0)
        fprintf(stderr, "stbl: evict long: after %d positions, tail %d, time constant %g\n", m->ev_long, m->ev_long_tail, m->ev_long_half);
}

void DsRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    const Cfg &c = m->c;
    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.scratch, NP = kMaxPos;
    switch (step) {
    case LoadStep::kConfig:
        ds_config(m, g);
        stbl_pf_ds_defaults();  // the prefill's STBL_PF_XSUM=1 and STBL_PF_STRIDED=2 unless set (ops/prefill_xsum.cu)
        break;
    case LoadStep::kWeights:
        ds_weights(m, g);
        break;
    case LoadStep::kFiles:  // STBL_ENG_DIRECT: the Engram rows through the O_DIRECT descriptors
        if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) ds_of(m)->eng_direct = atoi(ed);
        if (ds_of(m)->eng_direct && m->direct)
            for (int il : ds_of(m)->eng_layers)
                for (int r = 0; r < 2; r++) ds_of(m->L[il])->eng_rows.dfd[r] = m->rfd[ds_of(m->L[il])->eng_rows.shard[r]];
        break;
    case LoadStep::kRows: {  // the Engram rows' staging and (STBL_ENGRAM_URING, default on) their io_uring ring
        if ((ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads > 64) throw std::runtime_error("too many engram rows per layer");
        CK(cudaMallocHost(&ds_of(m)->eng_stage, (size_t)kMaxPos * std::max<size_t>(ds_of(m)->eng_layers.size(), 1) * 64 * 264));
        CK(cudaMalloc(&ds_of(m)->eng_raw, (size_t)kMaxPos * 64 * 264));
        const char *eu = getenv("STBL_ENGRAM_URING");
        if (!ds_of(m)->eng_layers.empty() && (!eu || !eu[0] || atoi(eu))) {
            RowRing &rr = ds_of(m)->eng_ring;
            rr.ur = std::make_unique<Uring>();
            ring_setup(*rr.ur, (unsigned)(kMaxPos * ds_of(m)->eng_layers.size() * 64 * 2));
            rr.left.assign(ds_of(m)->eng_layers.size(), 0);
            if ((ds_of(m)->eng_direct & 2) && m->direct && m->dio_align >= 256) {  // a row or its scales span at most 2 blocks
                rr.cp.resize(kMaxPos * ds_of(m)->eng_layers.size() * 64 * 2);
                rr.dio = (uint8_t *)aligned_alloc(4096, (rr.cp.size() * 2 * m->dio_align + 4095) / 4096 * 4096);
            }
        }
        break;
    }
    case LoadStep::kStream:  // mHC's coefficients
        ds_of(m)->pre_mix = dalloc(NP * c.hc); ds_of(m)->pre_attn = dalloc(NP * c.hc); ds_of(m)->pre_ffn = dalloc(NP * c.hc);
        ds_of(m)->post = dalloc(NP * c.hc); ds_of(m)->comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kScratch:  // the attention's
        ds_of(m)->qr = dalloc(NP * ds_of(c)->q_rank); ds_of(m)->q = dalloc(NP * qd);
        ds_of(m)->o = dalloc(NP * qd);
        ds_of(m)->kvs = dalloc(NP * ds_of(c)->head_dim); ds_of(m)->compk = dalloc(NP * ds_of(c)->head_dim); ds_of(m)->compg = dalloc(NP * ds_of(c)->head_dim);
        ds_of(m)->low = dalloc(NP * ds_of(c)->o_groups * ds_of(c)->o_rank);
        ds_of(m)->idx_q = dalloc(NP * ds_of(c)->ih * ds_of(c)->idim); ds_of(m)->idx_w = dalloc(NP * ds_of(c)->ih); ds_of(m)->idx_score = dalloc(m->ctx);
        break;
    case LoadStep::kSwitches:
        if (const char *ab = getenv("STBL_ATTN_BATCH"); ab && ab[0]) ds_of(m)->attn_batch = atoi(ab) != 0;
        if (const char *fs = getenv("STBL_FUSE_SKIP"); fs && fs[0]) ds_of(m)->fuse_skip = atoi(fs);
        if (const char *hf = getenv("STBL_HC_FUSE"); hf && hf[0]) ds_of(m)->hc_fuse = atoi(hf) != 0;
        // STBL_KOLD (the earlier kernels, ops/common.cuh): the hc blocks ride only on the current ones, so STBL_KOLD implies
        // STBL_HC_RIDE=0 unless STBL_HC_RIDE is set, and both set non-zero is a contradiction
        if (const char *ko = getenv("STBL_KOLD"), *hr = getenv("STBL_HC_RIDE"); true) {
            const int kold = ko && ko[0] ? atoi(ko) : 0;
            if (hr && hr[0]) {
                ds_of(m)->hc_ride = atoi(hr) & 255;
                if (kold && ds_of(m)->hc_ride)
                    throw std::runtime_error(std::string("STBL_HC_RIDE=") + hr + " with STBL_KOLD=" + ko + ": the hc blocks ride only on "
                                             "the current kernels, which STBL_KOLD replaces; set STBL_HC_RIDE=0 or leave STBL_KOLD unset");
            } else if (kold) {
                ds_of(m)->hc_ride = 0;
                fprintf(stderr, "stbl: STBL_KOLD=%d: STBL_HC_RIDE off (the hc blocks ride only on the current kernels)\n", kold);
            }
        }
        ds_of(m)->xq2 = dalloc(NP * ds_of(c)->q_rank);
        ds_of(m)->pre_mix0 = ds_of(m)->pre_mix, ds_of(m)->h0 = m->h;
        break;
    case LoadStep::kLookahead:  // STBL_LENS (default on): the lens's buffers
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) ds_of(m)->lens = atoi(ln) != 0;
        if (ds_of(m)->lens) {
            ds_of(m)->lens_pre = dalloc(NP * c.hc), ds_of(m)->lens_post = dalloc(NP * c.hc), ds_of(m)->lens_comb = dalloc(NP * c.hc * c.hc);
            ds_of(m)->lens_t0 = dalloc(NP * c.dim), ds_of(m)->lens_xn = dalloc(NP * c.dim);
        }
        break;
    case LoadStep::kLate:  // Engram's values and keys; the eviction's tails
        ds_of(m)->eng_vals = dalloc(NP * 64 * 256); ds_of(m)->eng_kv = dalloc(NP * (c.hc + 1) * c.dim);
        ds_evict_switches(m);
        break;
    case LoadStep::kLate2:  // the attention's picks and the indexer's switches and batch buffers
        CK(cudaMalloc(&ds_of(m)->attn_idx, NP * (ds_of(c)->window + ds_of(c)->index_topk + 8) * sizeof(int)));
        CK(cudaMalloc(&ds_of(m)->picks, NP * ds_of(c)->index_topk * sizeof(int)));
        if (const char *v = getenv("STBL_IDX_BATCH"); v && v[0]) ds_of(m)->idx_batch = atoi(v) != 0;
        if (const char *v = getenv("STBL_IDX_SHARE"); v && v[0]) ds_of(m)->idx_share = atoi(v) != 0;
        if (ds_of(c)->idim != 128) ds_of(m)->idx_batch = false;  // stbl_pf_index_score's width
        if (const char *v = getenv("STBL_IDX_CAND"); v && v[0]) ds_of(m)->idx_cand = atoi(v) != 0;
        // fewer kept keys than picks possible past the threshold: the masked full row
        if ((int64_t)(ds_of(c)->cand_blocks - 1) * ds_of(c)->cand_block + 1 < ds_of(c)->index_topk) ds_of(m)->idx_cand = false;
        if (ds_of(m)->idx_batch && ds_of(m)->attn_batch) {
            ds_of(m)->ib_score = dalloc(NP * ((size_t)m->ctx + 8));
            CK(cudaMalloc(&ds_of(m)->ib_nd, (size_t)c.layers * 2 * NP * sizeof(int)));
            CK(cudaMallocHost(&ds_of(m)->ib_nh, (size_t)c.layers * 2 * NP * sizeof(int)));
            if (ds_of(c)->cand_layer >= 0 && m->ctx > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block) {
                ds_of(m)->ib_ldk = (size_t)m->ctx / ds_of(c)->cand_block + 8;
                CK(cudaMalloc(&ds_of(m)->ib_keep, NP * ds_of(m)->ib_ldk));
                ds_of(m)->ib_bs = dalloc(NP * ds_of(m)->ib_ldk);
                CK(cudaMalloc(&ds_of(m)->ib_nb, NP * sizeof(int)));
                CK(cudaMalloc(&ds_of(m)->ib_cpicks, NP * ds_of(c)->cand_blocks * sizeof(int)));
            }
        }
        break;
    case LoadStep::kGuess0:  // the guess's stream and its experts' sum
        ds_of(m)->sp_res = dalloc(NP * n);
        ds_of(m)->sp_sub = dalloc(NP * c.dim);
        break;
    case LoadStep::kGuess1:  // the guess's mHC coefficients
        ds_of(m)->sp_pre_attn = dalloc(NP * c.hc), ds_of(m)->sp_pre_ffn = dalloc(NP * c.hc), ds_of(m)->sp_post = dalloc(NP * c.hc);
        ds_of(m)->sp_comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kGuess2:  // the guess's attention picks
        CK(cudaMalloc(&ds_of(m)->sp_picks, NP * ds_of(c)->index_topk * sizeof(int)));
        break;
    }
}
