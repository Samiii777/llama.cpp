// regression test for the UMA memory reconciliation in ggml_backend_cuda_device_get_memory:
// the values reported by the driver must never be lowered to the host's available memory

#include <algorithm>
#include <cassert>
#include <cstddef>

static void reconcile(size_t & free, size_t & total, size_t available) {
    free  = std::max(free, available);
    total = std::max(total, free);
}

int main() {
    const size_t MiB = 1024 * 1024;

    // dedicated VRAM carveout (Strix Halo): the driver knows about more memory than the host has left
    {
        size_t free = 65372 * MiB, total = 65536 * MiB;
        reconcile(free, total, 29844 * MiB);
        assert(free  == 65372 * MiB);
        assert(total == 65536 * MiB);
    }

    // shared memory (DGX Spark): the host's available memory is the better estimate
    {
        size_t free = 512 * MiB, total = 512 * MiB;
        reconcile(free, total, 30000 * MiB);
        assert(free  == 30000 * MiB);
        assert(total == 30000 * MiB);
    }

    return 0;
}
