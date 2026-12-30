#ifndef INKLING_RUNNER_H
#define INKLING_RUNNER_H

enum { InkSlots = 64, InkBatch = 64, InkRewind = 256 };

typedef struct {
    unsigned int id, pos, slot;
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
enum { InkMore, InkStop, InkLength };
typedef struct { int slot, id, reason; } Completion;
const char *submit(Runner *, const int32_t *ids, int n, int limit, int *slot, int *reused);
const char *advance(Runner *, uint64_t cancelled, Completion *out, int *count);
void destroy(Runner *);
#ifdef __cplusplus
}
#endif
#endif
#endif
