// expertd: serves byte ranges of a model directory's files over RDMA, for an STBLarge worker that fills its expert cache
// from another machine's drive (cluster support: core/cluster_load.cu is the client).
//
//   expertd MODEL_DIR ADDR:PORT [ADDR:PORT ...]
//
// One thread a connection. A request names a file of MODEL_DIR (no path), a range of codes and an optional range of
// scales; the answer is a 32-byte header, then the codes' bytes, then the scales'. Reads are O_DIRECT, so nothing passes
// through this machine's page cache.
// There is no authentication and no encryption: it serves every file of MODEL_DIR to whoever can reach the address. Give it
// addresses of a private link only.
// Build: g++ -O2 -std=c++17 expertd.cpp -o expertd -lrdmacm -libverbs -lpthread
#include <rdma/rdma_cma.h>
#include <rdma/rdma_verbs.h>

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <map>
#include <string>
#include <thread>
#include <vector>

static const uint32_t kMagic = 0x444c5453;  // "STLD"
static const uint64_t kMaxCodes = 4u << 20, kMaxScales = 1u << 20, kAlign = 4096;

struct LdReq {  // 96 bytes
    uint32_t magic, seq;
    uint64_t off, bytes, soff, sbytes;
    char name[56];
};
struct LdRep {  // 32 bytes, then bytes + sbytes of payload
    uint32_t magic, seq, err, pad;
    uint64_t bytes, sbytes;
};

static std::string g_dir;
static std::atomic<uint64_t> g_bytes{0}, g_reqs{0}, g_ns_read{0}, g_ns_send{0};

static bool pread_all(int fd, uint8_t *buf, uint64_t len, uint64_t at, uint64_t need) {
    for (uint64_t got = 0; got < need;) {
        const ssize_t n = pread(fd, buf + got, len - got, (off_t)(at + got));
        if (n <= 0) return false;
        got += (uint64_t)n;
    }
    return true;
}

// One completion; false on an error or once the peer has gone (its disconnect arrives as an event on the id's channel,
// which is looked at while idle).
static bool poll_one(rdma_cm_id *id, ibv_cq *cq, ibv_wc &wc) {
    for (uint32_t spins = 0;; spins++) {
        const int k = ibv_poll_cq(cq, 1, &wc);
        if (k < 0) return false;
        if (k == 1) return wc.status == IBV_WC_SUCCESS;
        if (spins > 200000) {  // idle: do not hold a core
            usleep(200);
            rdma_cm_event *ev;
            if ((spins & 255) == 0 && rdma_get_cm_event(id->channel, &ev) == 0) {
                const bool gone = ev->event == RDMA_CM_EVENT_DISCONNECTED || ev->event == RDMA_CM_EVENT_DEVICE_REMOVAL;
                rdma_ack_cm_event(ev);
                if (gone) return false;
            }
        }
    }
}

static void serve(rdma_cm_id *id) {
    // out: [header][codes at a block boundary + its offset in the block][scales]; in: one request
    const uint64_t cap = kAlign + kMaxCodes + 2 * kAlign + kMaxScales + 2 * kAlign;
    uint8_t *out = nullptr, *sc = nullptr, *in = nullptr;
    if (posix_memalign((void **)&out, kAlign, cap) || posix_memalign((void **)&sc, kAlign, kMaxScales + 2 * kAlign) ||
        posix_memalign((void **)&in, kAlign, kAlign))
        return;
    ibv_mr *omr = rdma_reg_msgs(id, out, cap), *imr = rdma_reg_msgs(id, in, kAlign);
    if (!omr || !imr) {
        perror("expertd: registering buffers");
        return;
    }
    std::map<std::string, int> fds;
    if (rdma_post_recv(id, nullptr, in, kAlign, imr) || rdma_accept(id, nullptr)) {
        perror("expertd: accept");
        return;
    }
    fcntl(id->channel->fd, F_SETFL, fcntl(id->channel->fd, F_GETFL) | O_NONBLOCK);  // poll_one looks for a disconnect
    for (;;) {
        ibv_wc wc;
        if (!poll_one(id, id->recv_cq, wc)) break;
        const auto ta = std::chrono::steady_clock::now();
        const LdReq r = *(const LdReq *)in;
        if (wc.byte_len != sizeof(LdReq) || r.magic != kMagic) break;
        uint32_t err = 0;
        uint8_t *data = out + kAlign;  // the codes start here + (off % kAlign); the header goes right before them
        const uint64_t d = r.off % kAlign;
        if (r.bytes > kMaxCodes || r.sbytes > kMaxScales || memchr(r.name, 0, sizeof r.name) == nullptr || strchr(r.name, '/') || !r.name[0] ||
            !strcmp(r.name, ".") || !strcmp(r.name, "..")) {  // a plain file name of the directory, nothing else
            err = 1;
        } else {
            int fd;
            auto it = fds.find(r.name);
            if (it == fds.end()) {
                fd = open((g_dir + "/" + r.name).c_str(), O_RDONLY | O_DIRECT);
                if (fd >= 0) fds[r.name] = fd;  // (a name that does not open is not remembered: the table holds real files only)
            } else {
                fd = it->second;
            }
            if (fd < 0) err = 2;
            else if (r.bytes && !pread_all(fd, data, (d + r.bytes + kAlign - 1) / kAlign * kAlign, r.off - d, d + r.bytes)) err = 3;
            else if (r.sbytes) {
                const uint64_t sd = r.soff % kAlign;
                if (!pread_all(fd, sc, (sd + r.sbytes + kAlign - 1) / kAlign * kAlign, r.soff - sd, sd + r.sbytes)) err = 4;
                else memcpy(data + d + r.bytes, sc + sd, r.sbytes);
            }
        }
        const auto tb = std::chrono::steady_clock::now();
        LdRep rep = {kMagic, r.seq, err, 0, err ? 0 : r.bytes, err ? 0 : r.sbytes};
        uint8_t *msg = data + d - sizeof(LdRep);
        memcpy(msg, &rep, sizeof rep);
        const uint64_t len = sizeof(LdRep) + rep.bytes + rep.sbytes;
        if (rdma_post_recv(id, nullptr, in, kAlign, imr) || rdma_post_send(id, nullptr, msg, len, omr, 0)) break;
        if (!poll_one(id, id->send_cq, wc)) break;
        g_ns_read += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tb - ta).count();
        g_ns_send += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tb).count();
        g_bytes += rep.bytes + rep.sbytes, g_reqs++;
    }
    for (auto &kv : fds)
        if (kv.second >= 0) close(kv.second);
    rdma_disconnect(id);
    rdma_dereg_mr(omr), rdma_dereg_mr(imr);
    rdma_destroy_ep(id);
    free(out), free(sc), free(in);
}

static void listener(std::string where) {
    const size_t colon = where.rfind(':');
    const std::string addr = where.substr(0, colon), port = where.substr(colon + 1);
    rdma_addrinfo hints = {}, *res = nullptr;
    hints.ai_flags = RAI_PASSIVE, hints.ai_port_space = RDMA_PS_TCP;
    if (rdma_getaddrinfo(addr.c_str(), port.c_str(), &hints, &res)) {
        perror(("expertd: " + where).c_str());
        exit(1);
    }
    ibv_qp_init_attr qa = {};
    qa.cap.max_send_wr = 4, qa.cap.max_recv_wr = 4, qa.cap.max_send_sge = 1, qa.cap.max_recv_sge = 1;
    qa.qp_type = IBV_QPT_RC, qa.sq_sig_all = 1;
    rdma_cm_id *lid;
    if (rdma_create_ep(&lid, res, nullptr, &qa) || rdma_listen(lid, 64)) {
        perror(("expertd: listening on " + where).c_str());
        exit(1);
    }
    rdma_freeaddrinfo(res);
    fprintf(stderr, "expertd: serving %s on %s\n", g_dir.c_str(), where.c_str());
    for (;;) {
        rdma_cm_id *id;
        if (rdma_get_request(lid, &id)) {
            perror("expertd: taking a connection");
            continue;
        }
        std::thread(serve, id).detach();
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: expertd MODEL_DIR ADDR:PORT [ADDR:PORT ...]\n");
        return 2;
    }
    g_dir = argv[1];
    std::vector<std::thread> ls;
    for (int i = 2; i < argc; i++) ls.emplace_back(listener, std::string(argv[i]));
    for (uint64_t last = 0;;) {
        sleep(5);
        const uint64_t b = g_bytes.load();
        const uint64_t q = g_reqs.load();
        if (b != last)
            fprintf(stderr, "expertd: %.1f GiB sent in %llu answers; per answer %.2f ms reading the drive, %.2f ms sending\n", b / 1073741824.0,
                    (unsigned long long)q, g_ns_read.load() / 1e6 / (q ? q : 1), g_ns_send.load() / 1e6 / (q ? q : 1));
        last = b;
    }
}
