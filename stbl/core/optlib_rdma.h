// Optional libraries (core/optlib.h), part 2: librdmacm and libibverbs, for the two-machine modes (core/cluster.h).
// STBL_HAVE_RDMA is set when their headers were found (-DSTBL_NO_RDMA: treat them as absent). As with cuBLAS, this library
// defines the functions it uses itself, hidden, as forwarders (core/optlib_rdma.cu); the libraries are opened when a
// cluster link is first made (STBL_CLUSTER_WORKER, stbl_cluster_serve, stbl_cluster_netload).
#if !defined(STBL_NO_RDMA) && defined(__has_include)
#if __has_include(<rdma/rdma_cma.h>) && __has_include(<rdma/rdma_verbs.h>)
#define STBL_HAVE_RDMA 1
#include <rdma/rdma_cma.h>
#include <rdma/rdma_verbs.h>
#endif
#endif
#ifndef STBL_HAVE_RDMA
struct rdma_cm_id;  // core/cluster.h keeps pointers to these
struct ibv_mr;
#endif
