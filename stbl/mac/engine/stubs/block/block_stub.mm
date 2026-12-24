// STUB of the block module (stbl/mac/block): loads nothing, every encode call is "not implemented yet".
#include "block/block.h"

namespace stbl::mac::block {
struct Block {
    int stub = 1;
};
Block *load(Ctx *, st::Model *, const ModelCfg &, std::string &) { return new Block(); }
void unload(Block *b) { delete b; }
size_t resident_bytes(const Block *) { return 0; }
void embed(Block *, Step &, const Acts &, int) { throw NotImplemented("block::embed"); }
void attn_in(Block *, Step &, int, const Acts &, int) { throw NotImplemented("block::attn_in"); }
void attn_out(Block *, Step &, int, const Acts &, int) { throw NotImplemented("block::attn_out"); }
void router(Block *, Step &, int, const Acts &, int, const Route &) { throw NotImplemented("block::router"); }
void guess(Block *, Step &, int, const Acts &, int, const Route &, int) { throw NotImplemented("block::guess"); }
void shared(Block *, Step &, int, const Acts &, int) { throw NotImplemented("block::shared"); }
void combine(Block *, Step &, int, const Acts &, int, const Route &) { throw NotImplemented("block::combine"); }
void final_norm(Block *, Step &, const Acts &, int) { throw NotImplemented("block::final_norm"); }
void head(Block *, Step &, const Acts &, int, bool) { throw NotImplemented("block::head"); }
bool has_screen(const Block *) { return false; }
bool screened_ok(const Block *, int) { return false; }
}  // namespace stbl::mac::block
