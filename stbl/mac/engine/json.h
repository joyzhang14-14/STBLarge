// A small JSON reader for config.json (and the state's header): objects, arrays, numbers, strings, true / false / null.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stbl::mac::json {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    const Value *get(const std::string &k) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

// Throws std::runtime_error with the byte offset on malformed text.
Value parse(const std::string &text);

}  // namespace stbl::mac::json
