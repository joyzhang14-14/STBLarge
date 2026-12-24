// A reader of numpy .npz files written by np.savez (a zip of .npy entries, stored without compression): the arrays'
// dtype, shape and bytes. Enough for the ref module's golden files (~/mk-ref/dsv41-1214, docs/mac/ref.md).
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace npz {

struct Array {
    std::string dtype;  // numpy descr: "<f4", "<i8", "<i4"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
    size_t count() const {
        size_t n = 1;
        for (int64_t s : shape) n *= (size_t)s;
        return n;
    }
    std::vector<float> f32() const {
        if (dtype != "<f4") throw std::runtime_error("npz: not float32: " + dtype);
        std::vector<float> v(count());
        memcpy(v.data(), data.data(), v.size() * 4);
        return v;
    }
    std::vector<int64_t> i64() const {
        std::vector<int64_t> v(count());
        if (dtype == "<i8") memcpy(v.data(), data.data(), v.size() * 8);
        else if (dtype == "<i4")
            for (size_t i = 0; i < v.size(); i++) v[i] = ((const int32_t *)data.data())[i];
        else if (dtype == "<i2")
            for (size_t i = 0; i < v.size(); i++) v[i] = ((const int16_t *)data.data())[i];
        else throw std::runtime_error("npz: not an integer array: " + dtype);
        return v;
    }
};

inline std::map<std::string, Array> load(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("npz: cannot open " + path);
    std::map<std::string, Array> out;
    for (;;) {
        uint8_t h[30];
        if (fread(h, 1, 30, f) != 30) break;
        const uint32_t sig = h[0] | h[1] << 8 | h[2] << 16 | (uint32_t)h[3] << 24;
        if (sig != 0x04034b50) break;  // the central directory: done
        const uint16_t method = h[8] | h[9] << 8, nlen = h[26] | h[27] << 8, xlen = h[28] | h[29] << 8;
        uint64_t csize = h[18] | h[19] << 8 | h[20] << 16 | (uint64_t)h[21] << 24;
        std::string name(nlen, '\0');
        if (fread(&name[0], 1, nlen, f) != nlen) throw std::runtime_error("npz: truncated " + path);
        std::vector<uint8_t> extra(xlen);
        if (xlen && fread(extra.data(), 1, xlen, f) != xlen) throw std::runtime_error("npz: truncated " + path);
        if (csize == 0xffffffffu)  // zip64: the sizes in the extra field
            for (size_t p = 0; p + 4 <= extra.size();) {
                const uint16_t id = extra[p] | extra[p + 1] << 8, len = extra[p + 2] | extra[p + 3] << 8;
                if (id == 1) {
                    uint64_t usize, cs;
                    memcpy(&usize, &extra[p + 4], 8), memcpy(&cs, &extra[p + 12], 8);
                    csize = cs;
                    break;
                }
                p += 4 + len;
            }
        if (method != 0) throw std::runtime_error("npz: compressed entry " + name + " (np.savez_compressed is not read)");
        std::vector<uint8_t> raw(csize);
        if (csize && fread(raw.data(), 1, csize, f) != csize) throw std::runtime_error("npz: truncated " + path);
        // .npy: magic, version, header length, a dict text
        if (raw.size() < 10 || memcmp(raw.data(), "\x93NUMPY", 6)) throw std::runtime_error("npz: not .npy: " + name);
        const int major = raw[6];
        size_t hl, off;
        if (major == 1) hl = raw[8] | raw[9] << 8, off = 10;
        else hl = raw[8] | raw[9] << 8 | raw[10] << 16 | (size_t)raw[11] << 24, off = 12;
        const std::string hdr((const char *)raw.data() + off, hl);
        Array a;
        const size_t d0 = hdr.find("'descr':");
        const size_t q1 = hdr.find('\'', d0 + 8), q2 = hdr.find('\'', q1 + 1);
        a.dtype = hdr.substr(q1 + 1, q2 - q1 - 1);
        if (hdr.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("npz: Fortran order " + name);
        const size_t s0 = hdr.find('(', hdr.find("'shape':")), s1 = hdr.find(')', s0);
        const std::string sh = hdr.substr(s0 + 1, s1 - s0 - 1);
        for (size_t p = 0; p < sh.size();) {
            while (p < sh.size() && (sh[p] == ' ' || sh[p] == ',')) p++;
            if (p >= sh.size()) break;
            a.shape.push_back(strtoll(sh.c_str() + p, nullptr, 10));
            while (p < sh.size() && sh[p] != ',') p++;
        }
        a.data.assign(raw.begin() + off + hl, raw.end());
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
        out[name] = std::move(a);
    }
    fclose(f);
    return out;
}

}  // namespace npz
