package mlx

// Local probe (not for upstream): Metal command buffer GPU intervals.

/*
#cgo darwin CFLAGS: -x objective-c
int zz_cbtrace_install(void);
double zz_cbtrace_now(void);
long zz_cbtrace_count(void);
void zz_cbtrace_get(long i, double *s, double *e);
const char *zz_cbtrace_name(long i);
void zz_hist_start(void);
char *zz_hist_stop(void);
#include <stdlib.h>
*/
import "C"

import "unsafe"

import "os"

var CBTraceOn = os.Getenv("INK_CBTRACE") != ""

// CBTraceInstall hooks command buffer commits; call before the first eval.
func CBTraceInstall() int {
	if !CBTraceOn {
		return 0
	}
	return int(C.zz_cbtrace_install())
}

// CBTraceNow is the host clock in the command buffers' time base.
func CBTraceNow() float64 { return float64(C.zz_cbtrace_now()) }

// CBTraceCount is the number of completed command buffers recorded.
func CBTraceCount() int64 { return int64(C.zz_cbtrace_count()) }

// CBTraceGet returns command buffer i's GPU start and end.
func CBTraceGet(i int64) (float64, float64) {
	var s, e C.double
	C.zz_cbtrace_get(C.long(i), &s, &e)
	return float64(s), float64(e)
}

// CBTraceName returns the kernels command buffer i's encoders set.
func CBTraceName(i int64) string { return C.GoString(C.zz_cbtrace_name(C.long(i))) }

// DispatchHistStart counts dispatches by kernel until DispatchHistStop.
func DispatchHistStart() { C.zz_hist_start() }

// DispatchHistStop returns the dispatch counts, most frequent first.
func DispatchHistStop() string {
	p := C.zz_hist_stop()
	defer C.free(unsafe.Pointer(p))
	return C.GoString(p)
}
