#ifndef INKLING_RUNNER_H
#define INKLING_RUNNER_H

#if defined(__APPLE__) || defined(__METAL_VERSION__)
enum { InkBatch = 4096 };
#else
enum { InkBatch = 8192 };
#endif
enum { InkPage = 128, InkSlots = 64, InkRewind = 3*InkPage, InkCopy = 128, InkEOS = 200006, InkMask = 200056 };

// Unverified rows count against the rewind until they are overwritten.
enum { InkTail = 3+InkRewind };

typedef struct {
    unsigned int id, pos, slot;
    // The first entries also describe the attention tiles of this batch.
    unsigned short first, count;
    unsigned short slotFirst, slotCount;
} Token;

#if !defined(__METAL_VERSION__) && !defined(__CUDACC__)
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Runner Runner;
Runner *create(void);
const char *tensor(Runner *, const char *name, const char *type, const char *path, int64_t offset, int64_t bytes);
const char *load(Runner *, const char *source, int gguf, int context, int slots);
int capacity(Runner *);
const char *disk_cache(Runner *, const char *dir, int64_t bytes);
enum { InkMore, InkStop, InkLength };
typedef struct {
    uint64_t request;
    int id, reason, reused, generated;
    int64_t prompt_ns, decode_ns;
} Completion;
const char *submit(Runner *, uint64_t request, const int32_t *ids, int n, int max_tokens, int stop, int *wait_us);
void cancel_request(Runner *, uint64_t request);
const char *advance(Runner *, Completion *out, int *count);
void destroy(Runner *);
#ifdef __cplusplus
}
#endif
#endif
#endif
