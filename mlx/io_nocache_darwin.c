// An MLX reader that bypasses the page cache. Weights are copied into their
// own buffers, so caching the file as well doubles memory use while a large
// model loads.

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "generated.h"

typedef struct {
  int fd;
  off_t pos;
  char* label;
} nocache_file;

static size_t pread_full(int fd, char* data, size_t n, off_t off) {
  size_t done = 0;
  while (done < n) {
    // macOS rejects reads of more than INT_MAX bytes.
    size_t want = n - done > INT_MAX ? INT_MAX : n - done;
    ssize_t m = pread(fd, data + done, want, off + (off_t)done);
    if (m < 0 && errno == EINTR) {
      continue;
    }
    if (m <= 0) {
      break;
    }
    done += (size_t)m;
  }
  return done;
}

// F_NOCACHE only skips the page cache for reads whose offset, buffer and
// length are page aligned, and safetensors payloads start anywhere. Read
// aligned spans into an aligned bounce buffer and copy out the wanted bytes.
enum { nc_bounce = 8 << 20 };

static size_t pread_uncached(int fd, char* data, size_t n, off_t off) {
  const size_t page = (size_t)getpagesize();
  char* bounce = NULL;
  if (posix_memalign((void**)&bounce, page, nc_bounce) != 0) {
    return pread_full(fd, data, n, off);
  }
  size_t done = 0;
  while (done < n) {
    off_t pos = off + (off_t)done;
    off_t start = pos & ~(off_t)(page - 1);
    size_t skip = (size_t)(pos - start);
    size_t want = skip + (n - done);
    size_t len = want > nc_bounce ? nc_bounce : (want + page - 1) & ~(page - 1);
    size_t got = pread_full(fd, bounce, len, start);
    if (got <= skip) {
      break;
    }
    size_t use = got - skip;
    if (use > n - done) {
      use = n - done;
    }
    memcpy(data + done, bounce + skip, use);
    done += use;
    if (got < len) {
      break;
    }
  }
  free(bounce);
  return done;
}

static bool nc_is_open(void* d) { return ((nocache_file*)d)->fd >= 0; }
static bool nc_good(void* d) { return ((nocache_file*)d)->fd >= 0; }
static size_t nc_tell(void* d) { return (size_t)((nocache_file*)d)->pos; }

static int nc_seek(void* d, int64_t off, int whence) {
  nocache_file* f = d;
  off_t base = 0;
  if (whence == SEEK_CUR) {
    base = f->pos;
  } else if (whence == SEEK_END) {
    struct stat st;
    if (fstat(f->fd, &st) != 0) {
      return -1;
    }
    base = st.st_size;
  }
  if (base + off < 0) {
    return -1;
  }
  f->pos = base + off;
  return 0;
}

static size_t nc_read(void* d, char* data, size_t n) {
  nocache_file* f = d;
  size_t m = pread_full(f->fd, data, n, f->pos);
  f->pos += (off_t)m;
  return m;
}

static size_t nc_read_at_offset(void* d, char* data, size_t n, size_t off) {
  return pread_uncached(((nocache_file*)d)->fd, data, n, (off_t)off);
}

static const char* nc_label(void* d) { return ((nocache_file*)d)->label; }

static void nc_free(void* d) {
  nocache_file* f = d;
  if (f->fd >= 0) {
    close(f->fd);
  }
  free(f->label);
  free(f);
}

mlx_io_reader mlx_nocache_reader_new(const char* path) {
  mlx_io_reader none = {NULL};
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return none;
  }
  fcntl(fd, F_NOCACHE, 1);
  nocache_file* f = calloc(1, sizeof(*f));
  if (f == NULL) {
    close(fd);
    return none;
  }
  f->fd = fd;
  f->label = strdup(path);
  mlx_io_vtable vtable = {
      nc_is_open, nc_good, nc_tell, nc_seek, nc_read, nc_read_at_offset, NULL, nc_label, nc_free,
  };
  mlx_io_reader reader = mlx_io_reader_new(f, vtable);
  if (reader.ctx == NULL) {
    nc_free(f);
  }
  return reader;
}
