// Round-trips tensor data through ggml_backend_tensor_set/get using host pointers that are
// deliberately not page-aligned. Backends must not assume any alignment of the caller's buffer:
// the Metal backend used to wrap it with newBufferWithBytesNoCopy, which requires page alignment
// and returns nil otherwise, aborting on every offloaded op on non-unified-memory devices.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#    include <malloc.h>
#else
#    include <unistd.h>
#endif

static size_t get_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    return (size_t) sysconf(_SC_PAGESIZE);
#endif
}

// page-aligned block, so that base + misalign has exactly the requested misalignment
struct aligned_block {
    void * base = nullptr;

    aligned_block(size_t page, size_t size) {
#ifdef _WIN32
        base = _aligned_malloc(size, page);
#else
        base = aligned_alloc(page, ((size + page - 1) / page) * page);
#endif
    }

    ~aligned_block() {
#ifdef _WIN32
        _aligned_free(base);
#else
        free(base);
#endif
    }
};

static bool test_backend(ggml_backend_t backend, size_t page) {
    const size_t n_bytes = 4 * page;

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, n_bytes);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        printf("    failed to allocate tensor\n");
        return false;
    }

    // misalignments observed in practice, plus the aligned case as a control
    const size_t misaligns[] = { 0, 1, 8, 576, 1264, 2192, 3552, page - 1 };
    const size_t sizes[]     = { 1, 4, 172, 2048, 4096 };

    for (size_t misalign : misaligns) {
        for (size_t size : sizes) {
            aligned_block src(page, size + page);
            aligned_block dst(page, size + page);
            if (!src.base || !dst.base) {
                printf("    allocation failed\n");
                return false;
            }

            uint8_t * src_data = (uint8_t *) src.base + misalign;
            uint8_t * dst_data = (uint8_t *) dst.base + misalign;

            for (size_t i = 0; i < size; ++i) {
                src_data[i] = (uint8_t) (i * 31 + misalign + 1);
            }
            memset(dst_data, 0, size);

            // a non-zero tensor offset is what makes the destination pointer misaligned in practice
            const size_t offset = misalign % 8 == 0 ? 8 : 0;

            ggml_backend_tensor_set(t, src_data, offset, size);
            ggml_backend_tensor_get(t, dst_data, offset, size);

            if (memcmp(src_data, dst_data, size) != 0) {
                printf("    FAIL: misalign=%zu size=%zu offset=%zu: data mismatch\n", misalign, size, offset);
                return false;
            }
        }
    }

    return true;
}

int main() {
    const size_t page = get_page_size();

    printf("page size: %zu\n", page);

    size_t n_ok = 0;
    size_t n    = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        printf("  device %zu/%zu: %s\n", i + 1, ggml_backend_dev_count(), ggml_backend_dev_name(dev));

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("    failed to initialize, skipping\n");
            continue;
        }

        n++;

        if (test_backend(backend.get(), page)) {
            printf("    OK\n");
            n_ok++;
        }
    }

    printf("%zu/%zu backends passed\n", n_ok, n);

    if (n_ok != n) {
        printf("FAIL\n");
        return 1;
    }

    printf("OK\n");
    return 0;
}
