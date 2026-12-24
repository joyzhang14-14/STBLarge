// Can the expert pool give memory back to the system while it lives, and take it again? Allocates n shared MTLBuffers
// of g GiB, fills them on the GPU, then marks half of them purgeable-empty and back; prints the process's physical
// footprint, the system's wired memory and the buffers' GPU addresses at each step.
//   test_purge [n=4] [g=4]
#include <chrono>
#include <cstdio>
#include <mach/mach.h>
#include <unistd.h>
#include <vector>
#import <Metal/Metal.h>
static double footprint_gb() {
    task_vm_info_data_t i;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &c);
    return i.phys_footprint / 1e9;
}
static double wired_gb() {
    vm_statistics64_data_t v;
    mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &c);
    return v.wire_count * 16384.0 / 1e9;
}
int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 4;
    const size_t g = (size_t)(argc > 2 ? atof(argv[2]) : 4) << 30;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::vector<id<MTLBuffer>> b;
    auto fill = [&](int i0, int i1, uint8_t v) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int i = i0; i < i1; i++) [e fillBuffer:b[i] range:NSMakeRange(0, g) value:v];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    };
    auto show = [&](const char *what) {
        printf("%-34s footprint %6.1f GB  wired %6.1f GB  addr", what, footprint_gb(), wired_gb());
        for (auto x : b) printf(" %llx", (unsigned long long)x.gpuAddress);
        printf("\n");
        fflush(stdout);
    };
    show("start");
    for (int i = 0; i < n; i++) b.push_back([dev newBufferWithLength:g options:MTLResourceStorageModeShared]);
    show("allocated");
    fill(0, n, 7);
    show("filled on the GPU");
    auto t = std::chrono::steady_clock::now();
    for (int i = n / 2; i < n; i++) [b[i] setPurgeableState:MTLPurgeableStateEmpty];
    printf("purge took %.3f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    show("second half purgeable-empty");
    t = std::chrono::steady_clock::now();
    int lost = 0;
    for (int i = n / 2; i < n; i++) lost += [b[i] setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty;
    printf("back to non-volatile in %.3f s (%d reported emptied)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(), lost);
    show("non-volatile again, untouched");
    const uint8_t *p = (const uint8_t *)b[n - 1].contents;
    printf("first bytes of a purged buffer: %d %d (kept one: %d)\n", p[0], p[g / 2], ((const uint8_t *)b[0].contents)[0]);
    t = std::chrono::steady_clock::now();
    fill(n / 2, n, 9);
    printf("refill on the GPU %.3f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    show("refilled");
    printf("check: %d %d\n", p[0], p[g - 1]);
    // the other way: release the second half and allocate it again (the GPU addresses may change)
    for (int i = n / 2; i < n; i++) b[i] = nil;
    b.resize(n / 2);
    usleep(200000);
    show("second half released");
    t = std::chrono::steady_clock::now();
    for (int i = n / 2; i < n; i++) b.push_back([dev newBufferWithLength:g options:MTLResourceStorageModeShared]);
    fill(n / 2, n, 5);
    printf("allocated again and filled in %.3f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    show("second half again");
    return 0;
}
