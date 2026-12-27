//go:build darwin

package mlx

/*
#include "generated.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char *path;
    struct stat source;
    int64_t pos;
} direct_reader;

static bool direct_open(void *ctx) { return true; }
static const char *direct_label(void *ctx) {
    return ((direct_reader *)ctx)->path;
}
static size_t direct_tell(void *ctx) {
    return ((direct_reader *)ctx)->pos;
}
static int direct_seek(void *ctx, int64_t offset, int whence) {
    direct_reader *reader = ctx;
    int64_t base;
    switch (whence) {
    case SEEK_SET: base = 0; break;
    case SEEK_CUR: base = reader->pos; break;
    case SEEK_END: base = reader->source.st_size; break;
    default: return -1;
    }
    if (offset < -base || offset > reader->source.st_size - base) return -1;
    reader->pos = base + offset;
    return 0;
}
static size_t direct_read_at(void *ctx, char *dst, size_t len, size_t offset) {
    const size_t read_limit = 8 << 20;
    direct_reader *reader = ctx;
    if (len == 0 || offset >= (size_t)reader->source.st_size) return 0;
    if (len > (size_t)reader->source.st_size - offset) {
        len = (size_t)reader->source.st_size - offset;
    }
    // The lazy load may hold more blobs than the process can keep open.
    // Set the policy on the same descriptor used by pread.
    int fd = open(reader->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat current;
    // Reusing a model blob can update its timestamps.
    if (fstat(fd, &current) != 0 ||
        current.st_dev != reader->source.st_dev ||
        current.st_ino != reader->source.st_ino ||
        current.st_size != reader->source.st_size ||
        fcntl(fd, F_NOCACHE, 1) < 0) {
        close(fd);
        return 0;
    }
    // Safetensors payloads and MLX's destination can both be unaligned.
    // Use an aligned buffer and read whole pages to avoid cached reads.
    size_t page = (size_t)getpagesize();
    void *buffer;
    if (posix_memalign(&buffer, page, read_limit) != 0) {
        close(fd);
        return 0;
    }
    size_t read = 0;
    while (read < len) {
        size_t position = offset + read;
        size_t leading = position % page;
        size_t next = len - read;
        if (next > read_limit - leading) next = read_limit - leading;
        size_t aligned_length = (leading + next + page - 1) / page * page;
        ssize_t n = pread(fd, buffer, aligned_length, position - leading);
        if (n < 0 && errno == EINTR) continue;
        if (n <= (ssize_t)leading) break;
        size_t available = (size_t)n - leading;
        if (available > next) available = next;
        memcpy(dst + read, (char *)buffer + leading, available);
        read += available;
        if (available < next) break;
    }
    free(buffer);
    close(fd);
    return read;
}
static size_t direct_read(void *ctx, char *dst, size_t len) {
    direct_reader *reader = ctx;
    size_t read = direct_read_at(ctx, dst, len, reader->pos);
    reader->pos += read;
    return read;
}
static void direct_free(void *ctx) {
    direct_reader *reader = ctx;
    free(reader->path);
    free(reader);
}
static int direct_load(
    mlx_map_string_to_array *arrays, mlx_map_string_to_string *meta,
    const char *path, mlx_stream stream
) {
    struct stat info;
    if (stat(path, &info) < 0 || !S_ISREG(info.st_mode) || info.st_size < (32 << 20)) {
        return mlx_load_safetensors(arrays, meta, path, stream);
    }
    direct_reader *reader = calloc(1, sizeof(*reader));
    if (!reader) return -1;
    reader->path = strdup(path);
    if (!reader->path) { free(reader); return -1; }
    reader->source = info;
    mlx_io_vtable vtable = {
        .is_open = direct_open, .good = direct_open, .tell = direct_tell,
        .seek = direct_seek, .read = direct_read, .read_at_offset = direct_read_at,
        .label = direct_label, .free = direct_free,
    };
    mlx_io_reader io = mlx_io_reader_new(reader, vtable);
    if (!io.ctx) { direct_free(reader); return -1; }
    int result = mlx_load_safetensors_reader(arrays, meta, io, stream);
    int cleanup = mlx_io_reader_free(io);
    return result != 0 ? result : cleanup;
}
*/
import "C"

import "iter"

// LoadUncached loads large safetensors blobs without populating the file cache.
func LoadUncached(path string) iter.Seq2[string, *Array] {
	return loadArrays(path, func(path string) (*SafetensorsFile, error) {
		return openSafetensors(path, func(out *SafetensorsFile, path *C.char, stream C.mlx_stream) C.int {
			return C.direct_load(&out.arrays, &out.metadata, path, stream)
		})
	})
}
