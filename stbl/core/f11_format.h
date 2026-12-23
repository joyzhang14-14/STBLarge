// The F11 encoding of a BF16 matrix (STBL_F11_RES for resident matrices, STBL_F11 for experts): lossless, 11 bits a value. Each value
// keeps its raw byte (sign and the 7 mantissa bits) and a 3-bit exponent code: the row's base + code for codes 0..6; code 7 is an
// exception, whose exponent byte is the next entry of its (row, thread)'s exceptions. The base of a row is the lowest start of the 7
// exponents that cover most of its values. Decoded, a block gives back the matrix's BF16 bits exactly; the kernels (ops/gemv_f11.cu)
// take every value in the order the BF16 GEMV takes it, so their outputs are bit for bit those on the decoded matrix. Shared by the
// converters (stbl/f12resconv.cpp --format f11), the loads and the tests. Not a compile unit and no includes of its own (the includer
// has <stdint.h>, <string.h> and <vector>; the qwen recipe takes it inside model.cu's namespace, as wv12_format.h).
//
// Two layouts, the value-to-thread maps of the two BF16 kernels (both: the accumulator of residue l = 4 j + m of a row takes the
// values i == l mod 32 in order, then the same butterfly):
// K (kc5's map; experts and resident matrices with k % 512 != 0; rows % 4 == 0, k % 32 == 0): a row of k values is k / 512
//   segments of 704 bytes, then a tail of t = k % 512 values. Value c of a segment is the m = c % 4'th of thread j = (c % 32) / 4 in
//   block b = c / 32. Segment: 512 raw bytes as in f12 (value c at ((b / 4) * 8 + j) * 16 + (b % 4) * 4 + m: a thread's 4 raw bytes
//   of a block in one word, its blocks 4 g .. 4 g + 3 in one 16-byte word) then 192 bytes of codes, thread j's 24 at 512 + 24 j, the
//   code of its value q = 4 b + m at bit 3 q. Tail (t % 32 == 0, nb = t / 32 blocks): t raw bytes, a full group g < nb / 4 of 4
//   blocks at 128 g + 16 j + (b % 4) * 4 + m, the last nb % 4 blocks (p of them) at (nb / 4) * 128 + 4 p j + (b % 4) * 4 + m; then
//   thread j's tail codes at t + j * tail_cb(t) (3 t / 8 bits rounded up to 8 bytes), value q = 4 b + m at bit 3 q.
//   Row record (RecK, 16 bytes): the row's first exception in the exception list (one list for all experts, the index global; a
//   resident block's own list from 0), its base, the exceptions of threads 0..6 and of the row. A row's exceptions are in thread order,
//   each thread's in its values' order (segments, blocks, m).
// W (gemv_wv's map; resident matrices with k % 512 == 0; rows % 4 == 0): stage s (512 values) of the group of 4 rows G = r / 4 is
//   2816 bytes at (G * (k / 512) + s) * 2816: the 4 rows' 512 raw bytes (row q at 512 q; lane l's 16 at 16 l, its value t = 0..15
//   being the stage's ((t / 8) * 32 + l) * 8 + t % 8, the values of its two 16-byte BF16 loads in gemv_wv) then 768 bytes of codes,
//   lane l's 24 bytes split as a 16-byte word at 2048 + 16 l (bits 0..127) and an 8-byte word at 2560 + 8 l (bits 128..191); row q's
//   value t at bit 48 q + 3 t of that 192-bit string.
//   Row record (RecW, 40 bytes): the row's first exception, its base, each lane's exceptions. A row's exceptions are in lane order,
//   each lane's in stage order, then t.
// A resident block: the dense part, the row records, the exceptions (one byte each), 8 zero bytes, zeros to a multiple of 4 KiB.
#pragma once

#if defined(__CUDACC__)
#define F11_HD __host__ __device__ __forceinline__
#elif defined(__HIP__)
#define F11_HD __host__ __device__ __attribute__((always_inline)) inline
#else
#define F11_HD inline
#endif

namespace f11 {

constexpr uint32_t kVersion = 1;
constexpr uint64_t kAlign = 4096;
constexpr int kSegVals = 512;
constexpr int kSegBytesK = 704;   // K: a segment, 512 raw + 192 code bytes
constexpr int kStageBytesW = 2816;  // W: a stage of a group of 4 rows, 4 x 512 raw + 768 code bytes
constexpr uint64_t kRecK = 16, kRecW = 40;
constexpr uint64_t kSlack = 8;  // zero bytes after the exceptions: a kernel reads the two words from its cursor's word on

struct RecK {
    uint32_t start;  // the row's first exception in the list
    uint8_t base;    // the exponent of code 0
    uint8_t cnt[7];  // exceptions of threads 0..6 in the row
    uint16_t n;      // exceptions of the row (thread 7's: n - cnt[0] - ... - cnt[6])
    uint16_t pad;
};
static_assert(sizeof(RecK) == kRecK, "f11 K record");
struct RecW {
    uint32_t start;   // the row's first exception in the list
    uint8_t base;     // the exponent of code 0
    uint8_t pad[3];
    uint8_t cnt[32];  // exceptions of lanes 0..31 in the row
};
static_assert(sizeof(RecW) == kRecW, "f11 W record");

// ---------------------------------------------------------------- the 4 values of a thread's block (host and device)
F11_HD uint32_t fsr(uint32_t lo, uint32_t hi, uint32_t sh) {  // (hi:lo) >> sh, sh 0..31: __funnelshift_r
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return (uint32_t)((((uint64_t)hi << 32) | lo) >> (sh & 31));
#endif
}
F11_HD uint32_t prm(uint32_t x, uint32_t y, uint32_t s) {  // __byte_perm: byte i of the result = byte (s >> 4 i) & 7 of y:x
#if defined(__CUDA_ARCH__)
    return __byte_perm(x, y, s);
#else
    const uint64_t v = ((uint64_t)y << 32) | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) r |= (uint32_t)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
    return r;
#endif
}

// The BF16 bits of 4 values (value m in the low 16 bits of out[m / 2] for m even, the high for m odd): raw their 4 raw bytes (byte m
// = value m's), c12 their 4 codes (value m's at bit 3 m), base4 the row's base in every byte. Exceptions: ew0 / ew1 the aligned
// words of the list at the thread's cursor's word and the next, cur the cursor (advanced by the block's exceptions). Branch free: an
// exception's exponent comes by one byte permute out of the exception bytes cur, cur + 1, ...
F11_HD void dec4(uint32_t raw, uint32_t c12, uint32_t base4, uint32_t ew0, uint32_t ew1, uint32_t &cur, uint32_t &ab, uint32_t &cd) {
    const uint32_t ids = (c12 & 7u) | ((c12 << 5) & 0x700u) | ((c12 << 10) & 0x70000u) | ((c12 << 15) & 0x7000000u);
    const uint32_t ex = ((ids + 0x01010101u) >> 3) & 0x01010101u;  // byte m 1: value m's code is 7
    const uint32_t exm = ex * 0xffu;
    const uint32_t pre = ex * 0x01010101u;                  // byte m: exceptions among values 0..m
    const uint32_t sb = pre - ex;                           // byte m: among 0..m - 1 (the byte value m takes)
    const uint32_t s1 = (sb | (sb >> 4)) & 0x00ff00ffu;     // bytes to selector nibbles
    const uint32_t sel = (s1 | (s1 >> 8)) & 0xffffu;
    const uint32_t e = prm(fsr(ew0, ew1, (cur & 3u) * 8), 0u, sel);
    const uint32_t exp4 = ((base4 + (ids & ~exm)) & ~exm) | (e & exm);  // base + code <= 255 for a code <= 6
    cur += pre >> 24;
    const uint32_t lo = (raw & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
    const uint32_t hi = (raw & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
    ab = prm(lo, hi, 0x5140), cd = prm(lo, hi, 0x7362);
}

// ---------------------------------------------------------------- shapes and sizes
inline bool shape_k(int rows, int k) { return rows >= 4 && rows % 4 == 0 && k >= 32 && k % 32 == 0; }
inline bool shape_w(int rows, int k) { return rows >= 4 && rows % 4 == 0 && k >= kSegVals && k % kSegVals == 0; }
inline bool shape_ok(int rows, int k) { return shape_k(rows, k); }  // every resident shape: W when k % 512 == 0, else K
inline bool is_w(int k) { return k % kSegVals == 0; }
inline int tail_cb(int t) { return ((3 * t + 63) / 64 + 7) / 8 * 8; }  // a thread's tail code bytes
inline uint64_t row_bytes_k(int k) {
    const int t = k % kSegVals;
    return (uint64_t)(k / kSegVals) * kSegBytesK + (t ? (uint64_t)t + 8ull * tail_cb(t) : 0);
}
inline uint64_t dense_bytes_k(int rows, int k) { return (uint64_t)rows * row_bytes_k(k); }
inline uint64_t dense_bytes_w(int rows, int k) { return (uint64_t)(rows / 4) * (k / kSegVals) * kStageBytesW; }
inline uint64_t dense_bytes(int rows, int k) { return is_w(k) ? dense_bytes_w(rows, k) : dense_bytes_k(rows, k); }
inline uint64_t rec_bytes(int k) { return is_w(k) ? kRecW : kRecK; }
// an expert's block (K layout; its exceptions in the one list): dense part and records, zeros to a multiple of 4 KiB
inline uint64_t expert_block_bytes(int rows, int k) { return (dense_bytes_k(rows, k) + (uint64_t)rows * kRecK + kAlign - 1) / kAlign * kAlign; }
inline uint64_t block_bytes(int rows, int k, uint64_t esc_n) {
    return (dense_bytes(rows, k) + (uint64_t)rows * rec_bytes(k) + esc_n + kSlack + kAlign - 1) / kAlign * kAlign;
}

// K: value c of a row of k values: its raw byte, the byte its thread's code bits start at (both in the row's bytes), the code's bit.
inline void place_k(int c, int k, uint64_t &raw_at, uint64_t &code_at, int &bit) {
    const int full = k / kSegVals * kSegVals, j = (c % 32) / 4, m = c % 4;
    if (c < full) {
        const uint64_t s0 = (uint64_t)(c / kSegVals) * kSegBytesK;
        const int b = (c % kSegVals) / 32;
        raw_at = s0 + ((b / 4) * 8 + j) * 16 + (b % 4) * 4 + m, code_at = s0 + 512 + 24 * j, bit = 3 * (4 * b + m);
        return;
    }
    const uint64_t t0 = (uint64_t)(k / kSegVals) * kSegBytesK;
    const int t = k % kSegVals, nb = t / 32, b = (c - full) / 32, g = b / 4, p = nb % 4;
    raw_at = t0 + (g < nb / 4 ? (uint64_t)128 * g + 16 * j : (uint64_t)(nb / 4) * 128 + 4 * p * j) + (b % 4) * 4 + m;
    code_at = t0 + t + (uint64_t)j * tail_cb(t), bit = 3 * (4 * b + m);
}
// W: value t (0..15) of lane l in a stage: its index among the stage's 512 values.
inline int value_w(int lane, int t) { return ((t / 8) * 32 + lane) * 8 + t % 8; }
// W: row r's value t of lane l in stage s: its raw byte, the stage's start, and its code's first bit in the lane's 192-bit string.
inline void place_w(int r, int s, int lane, int t, int k, uint64_t &raw_at, uint64_t &stage_at, int &bit) {
    stage_at = ((uint64_t)(r / 4) * (k / kSegVals) + s) * kStageBytesW;
    raw_at = stage_at + 512 * (r % 4) + 16 * lane + t, bit = 48 * (r % 4) + 3 * t;
}
// W: the byte holding bit b (0..191) of lane l's code string in a stage: bits 0..127 in its 16-byte word, 128..191 in its 8-byte one
inline uint64_t wbyte(int lane, int b) { return b < 128 ? 2048 + 16 * lane + b / 8 : 2560 + 8 * lane + (b - 128) / 8; }
inline void put3w(uint8_t *stage, int lane, int bit, uint32_t v) {
    for (int i = 0; i < 3; i++) stage[wbyte(lane, bit + i)] |= (uint8_t)(((v >> i) & 1u) << ((bit + i) % 8));
}
inline uint32_t get3w(const uint8_t *stage, int lane, int bit) {
    uint32_t v = 0;
    for (int i = 0; i < 3; i++) v |= (uint32_t)((stage[wbyte(lane, bit + i)] >> ((bit + i) % 8)) & 1u) << i;
    return v;
}

inline uint8_t row_base(const uint16_t *w, int k) {  // the lowest start of the 7 exponents that cover most of the row
    int h[256] = {0};
    for (int c = 0; c < k; c++) h[(w[c] >> 7) & 0xff]++;
    int best = -1, bb = 0, s = 0;
    for (int e = 0; e < 7; e++) s += h[e];
    for (int b = 0; b + 7 <= 256; b++) {
        if (s > best) best = s, bb = b;
        if (b + 7 < 256) s += h[b + 7] - h[b];
    }
    return (uint8_t)bb;
}
// a 3-bit code at bit `bit` of the bytes from p (it may cross a byte)
inline void put3(uint8_t *p, int bit, uint32_t v) {
    p[bit / 8] |= (uint8_t)(v << (bit % 8));
    if (bit % 8 > 5) p[bit / 8 + 1] |= (uint8_t)(v >> (8 - bit % 8));
}
inline uint32_t get3(const uint8_t *p, int bit) {
    const uint32_t two = p[bit / 8] | (bit % 8 > 5 ? (uint32_t)p[bit / 8 + 1] << 8 : 0u);
    return (two >> (bit % 8)) & 7u;
}

// ---------------------------------------------------------------- K: encode / decode (experts: one exception list)
// Encodes w (rows x k BF16 bits) into blk (dense_bytes_k + rows x kRecK bytes, all written) and appends the exceptions to esc; a row's
// start counts from esc_first + esc.size() at the call. False: a shape not taken, a thread of a row with more than 255 exceptions,
// or more than 2^32 exceptions.
inline bool encode_k(const uint16_t *w, int rows, int k, uint8_t *blk, std::vector<uint8_t> &esc, uint64_t esc_first) {
    if (!shape_k(rows, k)) return false;
    const uint64_t rowb = row_bytes_k(k);
    memset(blk, 0, dense_bytes_k(rows, k) + (uint64_t)rows * kRecK);
    std::vector<uint8_t> mine[8];
    for (int r = 0; r < rows; r++) {
        const uint16_t *v = w + (uint64_t)r * k;
        uint8_t *row = blk + (uint64_t)r * rowb;
        const int base = row_base(v, k);
        for (auto &x : mine) x.clear();
        for (int c = 0; c < k; c++) {
            uint64_t ra, ca;
            int bit;
            place_k(c, k, ra, ca, bit);
            const int e = (v[c] >> 7) & 0xff, d = e - base;
            const uint32_t code = d >= 0 && d < 7 ? (uint32_t)d : 7u;
            if (code == 7u) mine[(c % 32) / 4].push_back((uint8_t)e);
            row[ra] = (uint8_t)(((v[c] >> 8) & 0x80) | (v[c] & 0x7f));
            put3(row + ca, bit, code);
        }
        RecK R;
        memset(&R, 0, sizeof R);
        const uint64_t start = esc_first + esc.size();
        if (start > 0xffffffffull) return false;
        R.start = (uint32_t)start, R.base = (uint8_t)base;
        uint32_t n = 0;
        for (int j = 0; j < 8; j++) {
            if (mine[j].size() > 255) return false;
            if (j < 7) R.cnt[j] = (uint8_t)mine[j].size();
            n += (uint32_t)mine[j].size();
            esc.insert(esc.end(), mine[j].begin(), mine[j].end());
        }
        R.n = (uint16_t)n;
        memcpy(blk + dense_bytes_k(rows, k) + (uint64_t)r * kRecK, &R, kRecK);
    }
    return esc_first + esc.size() <= 0x100000000ull;
}

// Adds `add` to every row record's start (a block encoded with esc_first 0 moved to its place in the list). False on overflow.
inline bool rebase_k(uint8_t *blk, int rows, int k, uint64_t add) {
    uint8_t *rec = blk + dense_bytes_k(rows, k);
    for (int r = 0; r < rows; r++) {
        RecK R;
        memcpy(&R, rec + (uint64_t)r * kRecK, kRecK);
        if (R.start + add > 0xffffffffull) return false;
        R.start = (uint32_t)(R.start + add);
        memcpy(rec + (uint64_t)r * kRecK, &R, kRecK);
    }
    return true;
}

// The records of a K block consistent with esc_n exceptions from esc_first, as the kernel trusts them: each row's first exception
// where the previous row's end (the first at esc_first), the threads' counts within the row's, each base <= 249.
inline bool records_ok_k(const uint8_t *blk, int rows, int k, uint64_t esc_first, uint64_t esc_n) {
    if (!shape_k(rows, k)) return false;
    const uint8_t *rec = blk + dense_bytes_k(rows, k);
    uint64_t next = esc_first;
    for (int r = 0; r < rows; r++) {
        RecK R;
        memcpy(&R, rec + (uint64_t)r * kRecK, kRecK);
        uint32_t s = 0;
        for (int j = 0; j < 7; j++) s += R.cnt[j];
        if (R.start != next || R.base > 249 || s > R.n || R.n - s > 255) return false;
        next += R.n;
    }
    return next == esc_first + esc_n;
}

// Decodes a K block into out (rows x k BF16 bits); esc holds the list's entries esc_first .. esc_first + esc_n - 1. False when the
// records do not fit them.
inline bool decode_k(const uint8_t *blk, int rows, int k, const uint8_t *esc, uint64_t esc_first, uint64_t esc_n, uint16_t *out) {
    if (!shape_k(rows, k)) return false;
    const uint64_t rowb = row_bytes_k(k);
    const uint8_t *rec = blk + dense_bytes_k(rows, k);
    for (int r = 0; r < rows; r++) {
        RecK R;
        memcpy(&R, rec + (uint64_t)r * kRecK, kRecK);
        const uint8_t *row = blk + (uint64_t)r * rowb;
        uint64_t cur[8], c0 = R.start;
        for (int j = 0; j < 8; j++) cur[j] = c0, c0 += j < 7 ? R.cnt[j] : 0;
        uint64_t end[8];
        for (int j = 0; j < 7; j++) end[j] = cur[j] + R.cnt[j];
        end[7] = (uint64_t)R.start + R.n;
        if (end[7] < cur[7]) return false;
        for (int c = 0; c < k; c++) {
            uint64_t ra, ca;
            int bit;
            place_k(c, k, ra, ca, bit);
            const uint32_t rb = row[ra], code = get3(row + ca, bit);
            uint32_t e = R.base + code;
            if (code == 7u) {
                const int j = (c % 32) / 4;
                const uint64_t i = cur[j]++;
                if (i < esc_first || i >= esc_first + esc_n || i >= end[j]) return false;
                e = esc[i - esc_first];
            }
            out[(uint64_t)r * k + c] = (uint16_t)(((rb & 0x80u) << 8) | (e << 7) | (rb & 0x7fu));
        }
        for (int j = 0; j < 8; j++)
            if (cur[j] != end[j]) return false;
    }
    return true;
}

// ---------------------------------------------------------------- W: encode / decode (the block's own list)
inline bool encode_w(const uint16_t *w, int rows, int k, uint8_t *dense, uint8_t *rec, std::vector<uint8_t> &esc) {
    if (!shape_w(rows, k)) return false;
    const int ns = k / kSegVals;
    memset(dense, 0, dense_bytes_w(rows, k));
    std::vector<uint8_t> mine[32];
    for (int r = 0; r < rows; r++) {
        const uint16_t *v = w + (uint64_t)r * k;
        RecW R;
        memset(&R, 0, sizeof R);
        R.start = (uint32_t)esc.size(), R.base = row_base(v, k);
        for (auto &x : mine) x.clear();
        for (int s = 0; s < ns; s++)
            for (int lane = 0; lane < 32; lane++)
                for (int t = 0; t < 16; t++) {
                    const uint16_t x = v[s * kSegVals + value_w(lane, t)];
                    const int e = (x >> 7) & 0xff, d = e - R.base;
                    const uint32_t code = d >= 0 && d < 7 ? (uint32_t)d : 7u;
                    uint64_t ra, st;
                    int bit;
                    place_w(r, s, lane, t, k, ra, st, bit);
                    dense[ra] = (uint8_t)(((x >> 8) & 0x80) | (x & 0x7f));
                    put3w(dense + st, lane, bit, code);
                    if (code == 7u) mine[lane].push_back((uint8_t)e);
                }
        for (int lane = 0; lane < 32; lane++) {
            if (mine[lane].size() > 255) return false;
            R.cnt[lane] = (uint8_t)mine[lane].size();
            esc.insert(esc.end(), mine[lane].begin(), mine[lane].end());
        }
        memcpy(rec + (uint64_t)r * kRecW, &R, kRecW);
    }
    return esc.size() <= 0xffffffffull;
}

inline bool records_ok_w(const uint8_t *blk, int rows, int k, uint64_t esc_n) {
    if (!shape_w(rows, k)) return false;
    const uint8_t *rec = blk + dense_bytes_w(rows, k);
    uint64_t next = 0;
    for (int r = 0; r < rows; r++) {
        RecW R;
        memcpy(&R, rec + (uint64_t)r * kRecW, kRecW);
        if (R.start != next || R.base > 249) return false;
        for (int lane = 0; lane < 32; lane++) next += R.cnt[lane];
    }
    return next == esc_n;
}

inline bool decode_w(const uint8_t *blk, int rows, int k, const uint8_t *esc, uint64_t esc_n, uint16_t *out) {
    if (!records_ok_w(blk, rows, k, esc_n)) return false;
    const int ns = k / kSegVals;
    const uint8_t *rec = blk + dense_bytes_w(rows, k);
    for (int r = 0; r < rows; r++) {
        RecW R;
        memcpy(&R, rec + (uint64_t)r * kRecW, kRecW);
        uint64_t cur[32], c = R.start;
        for (int lane = 0; lane < 32; lane++) cur[lane] = c, c += R.cnt[lane];
        for (int s = 0; s < ns; s++)
            for (int lane = 0; lane < 32; lane++)
                for (int t = 0; t < 16; t++) {
                    uint64_t ra, st;
                    int bit;
                    place_w(r, s, lane, t, k, ra, st, bit);
                    const uint32_t code = get3w(blk + st, lane, bit), rb = blk[ra];
                    const uint32_t e = code == 7u ? esc[cur[lane]++] : R.base + code;
                    out[(uint64_t)r * k + s * kSegVals + value_w(lane, t)] = (uint16_t)(((rb & 0x80u) << 8) | (e << 7) | (rb & 0x7fu));
                }
        uint64_t first = R.start;
        for (int lane = 0; lane < 32; lane++) {
            if (cur[lane] != first + R.cnt[lane]) return false;
            first += R.cnt[lane];
        }
    }
    return true;
}

// ---------------------------------------------------------------- a resident block (either layout)
// The whole block of a matrix: dense, records, exceptions, zero slack and padding. False: a shape not taken, or a thread / lane of a
// row with more than 255 exceptions.
inline bool encode_block(const uint16_t *w, int rows, int k, std::vector<uint8_t> &blk, uint64_t &esc_n) {
    if (!shape_ok(rows, k)) return false;
    std::vector<uint8_t> esc;
    const uint64_t db = dense_bytes(rows, k), rb = (uint64_t)rows * rec_bytes(k);
    std::vector<uint8_t> dr(db + rb);
    const bool ok = is_w(k) ? encode_w(w, rows, k, dr.data(), dr.data() + db, esc) : encode_k(w, rows, k, dr.data(), esc, 0);
    if (!ok) return false;
    esc_n = esc.size();
    blk.assign(block_bytes(rows, k, esc_n), 0);
    memcpy(blk.data(), dr.data(), dr.size());
    if (esc_n) memcpy(blk.data() + dr.size(), esc.data(), esc_n);
    return true;
}
inline bool records_ok(const uint8_t *blk, int rows, int k, uint64_t esc_n) {
    return is_w(k) ? records_ok_w(blk, rows, k, esc_n) : records_ok_k(blk, rows, k, 0, esc_n);
}
inline bool decode_block(const uint8_t *blk, int rows, int k, uint64_t esc_n, uint16_t *out) {
    if (!shape_ok(rows, k) || !records_ok(blk, rows, k, esc_n)) return false;
    const uint8_t *esc = blk + dense_bytes(rows, k) + (uint64_t)rows * rec_bytes(k);
    return is_w(k) ? decode_w(blk, rows, k, esc, esc_n, out) : decode_k(blk, rows, k, esc, 0, esc_n, out);
}

}  // namespace f11
