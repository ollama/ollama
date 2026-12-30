#ifndef INKLING_RUNNER_H
#define INKLING_RUNNER_H

enum { InkBatch = 64, InkRewind = 256 };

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
const char *forward(Runner *, const Token *, int count, int outputs, int32_t *ids);
void destroy(Runner *);
#ifdef __cplusplus
}
#endif
#endif
#endif
