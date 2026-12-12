// Optional libraries: the forwarding functions for librdmacm and libibverbs (core/optlib_rdma.h). File scope, after
// core/optlib.cu.
#ifdef STBL_HAVE_RDMA
inline void *opt_rdma(const char *name) {
    static void *lib = opt_open("the two-machine mode (STBL_CLUSTER_WORKER, an expert worker)", {"librdmacm.so.1", "librdmacm.so"}, RTLD_NOW | RTLD_GLOBAL);
    return opt_sym(lib, "the two-machine mode", name);
}
inline void *opt_ibv(const char *name) {
    static void *lib = opt_open("the two-machine mode (STBL_CLUSTER_WORKER, an expert worker)", {"libibverbs.so.1", "libibverbs.so"}, RTLD_NOW | RTLD_GLOBAL);
    return opt_sym(lib, "the two-machine mode", name);
}
extern "C" {
OPT_HIDDEN int rdma_getaddrinfo(const char *node, const char *service, const struct rdma_addrinfo *hints, struct rdma_addrinfo **res) {
    static void *f = opt_rdma("rdma_getaddrinfo");
    return opt_call<int>(f, node, service, hints, res);
}
OPT_HIDDEN void rdma_freeaddrinfo(struct rdma_addrinfo *res) {
    static void *f = opt_rdma("rdma_freeaddrinfo");
    opt_call<void>(f, res);
}
OPT_HIDDEN int rdma_create_ep(struct rdma_cm_id **id, struct rdma_addrinfo *res, struct ibv_pd *pd, struct ibv_qp_init_attr *qp_init_attr) {
    static void *f = opt_rdma("rdma_create_ep");
    return opt_call<int>(f, id, res, pd, qp_init_attr);
}
OPT_HIDDEN void rdma_destroy_ep(struct rdma_cm_id *id) {
    static void *f = opt_rdma("rdma_destroy_ep");
    opt_call<void>(f, id);
}
OPT_HIDDEN int rdma_connect(struct rdma_cm_id *id, struct rdma_conn_param *conn_param) {
    static void *f = opt_rdma("rdma_connect");
    return opt_call<int>(f, id, conn_param);
}
OPT_HIDDEN int rdma_listen(struct rdma_cm_id *id, int backlog) {
    static void *f = opt_rdma("rdma_listen");
    return opt_call<int>(f, id, backlog);
}
OPT_HIDDEN int rdma_get_request(struct rdma_cm_id *listen, struct rdma_cm_id **id) {
    static void *f = opt_rdma("rdma_get_request");
    return opt_call<int>(f, listen, id);
}
OPT_HIDDEN int rdma_accept(struct rdma_cm_id *id, struct rdma_conn_param *conn_param) {
    static void *f = opt_rdma("rdma_accept");
    return opt_call<int>(f, id, conn_param);
}
OPT_HIDDEN int rdma_disconnect(struct rdma_cm_id *id) {
    static void *f = opt_rdma("rdma_disconnect");
    return opt_call<int>(f, id);
}
OPT_HIDDEN int rdma_get_cm_event(struct rdma_event_channel *channel, struct rdma_cm_event **event) {
    static void *f = opt_rdma("rdma_get_cm_event");
    return opt_call<int>(f, channel, event);
}
OPT_HIDDEN int rdma_ack_cm_event(struct rdma_cm_event *event) {
    static void *f = opt_rdma("rdma_ack_cm_event");
    return opt_call<int>(f, event);
}
// (the names in parentheses: verbs.h also has function-like macros of these names)
OPT_HIDDEN struct ibv_mr *(ibv_reg_mr)(struct ibv_pd *pd, void *addr, size_t length, int access) {
    static void *f = opt_ibv("ibv_reg_mr");
    return opt_call<struct ibv_mr *>(f, pd, addr, length, access);
}
OPT_HIDDEN int (ibv_dereg_mr)(struct ibv_mr *mr) {
    static void *f = opt_ibv("ibv_dereg_mr");
    return opt_call<int>(f, mr);
}
OPT_HIDDEN const char *(ibv_wc_status_str)(enum ibv_wc_status status) {
    static void *f = opt_ibv("ibv_wc_status_str");
    return opt_call<const char *>(f, status);
}
}  // extern "C"
#endif
