#pragma once
#include <cstddef>
#include <cstdint>

// Built-in architecture-dispatched backends. No external adapter is loaded.
extern "C" {
const char *fastllm_ep8_mega_moe_backend_name();
const char *fastllm_ep8_mega_moe_error();
int fastllm_ep8_mega_moe_max_rows();
size_t fastllm_ep8_mega_moe_workspace_bytes(int ranks);
int fastllm_ep8_mega_moe_init_workspace(void *, size_t, const int *, int, int);
int fastllm_ep8_mega_moe_supported();
void *fastllm_ep8_mega_moe_create(const void *const *, const void *const *,
    const void *const *, const void *const *, void *, size_t, const void *const *, int, int, int);
// Blackwell MXFP4 sources contain E2M1 values followed by one UE8M0 exponent per K32.
void *fastllm_ep8_mega_moe_create_mxfp4(const void *const *, const void *const *,
    void *, size_t, const void *const *, int, int, int);
// Every rank must participate. Zero rows represent an idle source rank;
// pointers must remain non-null, and no output rows are written for that rank.
int fastllm_ep8_mega_moe_run(void *, const void *, void *, const int32_t *, const float *, int);
// Zero device lengths mask padded rows inside the existing pre-dispatch kernel.
int fastllm_ep8_mega_moe_run_masked(void *, const void *, void *, const int32_t *, const float *, int, const int *);
// The common global row count selects a bounded decode arena. Every peer
// must pass the same capacity, even when its local input has zero rows.
int fastllm_ep8_mega_moe_decode_capacity(int inputRows, int ranks);
int fastllm_ep8_mega_moe_run_batched(void *, const void *, void *, const int32_t *, const float *, int, int capacity, const int *);
struct FastllmMimoMegaInputBuffers {
    void *qx = nullptr, *sf = nullptr, *qi = nullptr, *qs = nullptr, *combineReady = nullptr;
    int ranks = 0;
};
int fastllm_ep8_mega_moe_input_buffers(void *, int capacity, FastllmMimoMegaInputBuffers *out);
int fastllm_ep8_mega_moe_run_batched_prepacked(void *, const void *, void *, const int32_t *, const float *, int, int capacity, const int *);
int fastllm_ep8_mega_moe_run_batched_prepacked_noclean(void *, const void *, void *, const int32_t *, const float *, int, int capacity, const int *);
// All peers select this entry from their common maximum; a source can have zero rows.
constexpr int FastllmMegaVerifyRows = 8;
int fastllm_ep8_mega_moe_run_verify(void *, const void *, void *, const int32_t *, const float *, int, int capacity, const int *);
// Eager prefill may borrow dead activations instead of allocating a larger
// arena. Prepare enqueues local initialization; the caller must record its
// completion event and make all peer streams wait before Run. Keep every
// arena alive until all ranks finish.
// inputRows is the global row count, identical on every rank; it selects a
// bounded capacity without depending on rank-local buffer sizes.
// Prepare returns the row capacity, 0 for unsuitable storage, -1 on error.
size_t fastllm_ep8_mega_moe_prefill_workspace_bytes(int inputRows, int ranks);
int fastllm_ep8_mega_moe_prepare_prefill(void *, void *, size_t, int inputRows);
int fastllm_ep8_mega_moe_run_prefill(void *, const void *const *, const void *, void *,
    const int32_t *, const float *, int);
// One immutable, optional graph workspace per participating rank, shared by all layers.
void *fastllm_ep8_mega_moe_create_wide(void *layer, const int *devices, int ranks, int *capacity);
void fastllm_ep8_mega_moe_destroy_wide(void *plan);
int fastllm_ep8_mega_moe_run_wide(void *layer, void *plan, const void *x, void *y,
    const int32_t *index, const float *score, int rows, const int *live);
void fastllm_ep8_mega_moe_destroy(void *);
}

extern "C" int fastllm_ep8_mega_moe_weight_view(void*,const void**,bool*);
extern "C" int fastllm_ep8_mega_moe_weights(void*,const void**);

extern "C" int fastllm_ep8_mega_moe_group_supported(const int*,int);
extern "C" int fastllm_ep8_mega_moe_owns_packed_weights();
