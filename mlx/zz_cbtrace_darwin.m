// Local probe (not for upstream): records every Metal command buffer's GPU
// start and end times (INK_CBTRACE), host-clock seconds, and the compute
// pipelines (kernel function names) its encoders set.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <mach/mach_time.h>
#include <string.h>
#include <stdlib.h>

#define ZZ_CB_RING 262144
#define ZZ_NAME 480
static double zz_cb_start[ZZ_CB_RING], zz_cb_end[ZZ_CB_RING];
static char zz_cb_names[ZZ_CB_RING][ZZ_NAME];
static volatile long zz_cb_n, zz_cb_committed;
static IMP zz_cb_orig;
static char zz_pending[ZZ_NAME];
static int zz_pending_len;
static char zz_name_key;

static void zz_cb_commit(id self, SEL cmd) {
  long ci = zz_cb_committed++ % ZZ_CB_RING;
  memcpy(zz_cb_names[ci], zz_pending, ZZ_NAME);
  zz_pending[0] = 0;
  zz_pending_len = 0;
  [(id<MTLCommandBuffer>)self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    zz_cb_start[ci] = cb.GPUStartTime;
    zz_cb_end[ci] = cb.GPUEndTime;
    __sync_fetch_and_add(&zz_cb_n, 1);
  }];
  ((void (*)(id, SEL))zz_cb_orig)(self, cmd);
}

static void zz_note(const char *name) {
  if (!strncmp(name, "custom_kernel_", 14)) name += 14;
  if (!strncmp(name, "inkling2_", 9)) name += 9;
  int n = (int)strlen(name);
  if (n > 72) n = 72;
  if (zz_pending_len + n + 2 >= ZZ_NAME) return;
  if (zz_pending_len) zz_pending[zz_pending_len++] = '|';
  memcpy(zz_pending + zz_pending_len, name, n);
  zz_pending_len += n;
  zz_pending[zz_pending_len] = 0;
}

static IMP zz_set_pso_orig;
static NSMutableDictionary *zz_hist;
static volatile int zz_hist_on;
static NSString *zz_current;
void zz_hist_start(void) { zz_hist = [NSMutableDictionary dictionary]; zz_hist_on = 1; }
static void zz_hist_add(NSString *name) {
  if (!zz_hist_on || !name) return;
  NSNumber *n = zz_hist[name];
  zz_hist[name] = @(n.intValue + 1);
}
// zz_hist_stop returns "count name" lines, most frequent first; the caller frees it.
char *zz_hist_stop(void) {
  zz_hist_on = 0;
  NSArray *keys = [zz_hist keysSortedByValueUsingComparator:^NSComparisonResult(NSNumber *a, NSNumber *b) { return [b compare:a]; }];
  NSMutableString *out = [NSMutableString string];
  int total = 0;
  for (NSString *k in keys) total += [zz_hist[k] intValue];
  [out appendFormat:@"dispatches %d\n", total];
  for (NSString *k in keys) [out appendFormat:@"%6d %@\n", [zz_hist[k] intValue], k];
  return strdup(out.UTF8String);
}
static IMP zz_dispatch_orig, zz_dispatch_tg_orig, zz_dispatch2_orig;
static void zz_dispatch(id self, SEL cmd, MTLSize a, MTLSize b) {
  zz_hist_add(zz_current);
  ((void (*)(id, SEL, MTLSize, MTLSize))zz_dispatch_orig)(self, cmd, a, b);
}
static void zz_dispatch2(id self, SEL cmd, MTLSize a, MTLSize b) {
  zz_hist_add(zz_current);
  ((void (*)(id, SEL, MTLSize, MTLSize))zz_dispatch2_orig)(self, cmd, a, b);
}
static void zz_dispatch_tg(id self, SEL cmd, MTLSize a, MTLSize b) {
  zz_hist_add(zz_current);
  ((void (*)(id, SEL, MTLSize, MTLSize))zz_dispatch_tg_orig)(self, cmd, a, b);
}
static void zz_set_pso(id self, SEL cmd, id pso) {
  NSString *name = objc_getAssociatedObject(pso, &zz_name_key);
  zz_current = name ? name : @"?";
  zz_note(name ? name.UTF8String : "?");
  ((void (*)(id, SEL, id))zz_set_pso_orig)(self, cmd, pso);
}

static void zz_tag(id pso, NSString *name) {
  if (pso && name) objc_setAssociatedObject(pso, &zz_name_key, name, OBJC_ASSOCIATION_RETAIN);
}

static IMP zz_new_fn_orig, zz_new_fn_opt_orig, zz_new_desc_orig;
static id zz_new_fn(id self, SEL cmd, id fn, NSError **err) {
  id p = ((id (*)(id, SEL, id, NSError **))zz_new_fn_orig)(self, cmd, fn, err);
  zz_tag(p, [fn name]);
  return p;
}
static id zz_new_fn_opt(id self, SEL cmd, id fn, NSUInteger opt, id *refl, NSError **err) {
  id p = ((id (*)(id, SEL, id, NSUInteger, id *, NSError **))zz_new_fn_opt_orig)(self, cmd, fn, opt, refl, err);
  zz_tag(p, [fn name]);
  return p;
}
static id zz_new_desc(id self, SEL cmd, id desc, NSUInteger opt, id *refl, NSError **err) {
  id p = ((id (*)(id, SEL, id, NSUInteger, id *, NSError **))zz_new_desc_orig)(self, cmd, desc, opt, refl, err);
  zz_tag(p, [[(MTLComputePipelineDescriptor *)desc computeFunction] name]);
  return p;
}

static IMP zz_swizzle(Class c, SEL s, IMP imp) {
  Method m = class_getInstanceMethod(c, s);
  return m ? method_setImplementation(m, imp) : NULL;
}

// Encoder call counters (probe): counts selected encoder calls while the
// dispatch histogram runs.
#define ZZ_SEL_MAX 16
static IMP zz_sel_orig[ZZ_SEL_MAX];
static const char *zz_sel_name[ZZ_SEL_MAX];
static int zz_sel_n;
static void zz_count_sel(const char *name) {
  if (!zz_hist_on) return;
  zz_hist_add([NSString stringWithFormat:@"@%s", name]);
}
#define ZZ_TRAMP(i) \
  static void zz_tramp##i(id self, SEL cmd, void *a, void *b, void *c, void *d) { \
    zz_count_sel(zz_sel_name[i]); \
    ((void (*)(id, SEL, void *, void *, void *, void *))zz_sel_orig[i])(self, cmd, a, b, c, d); \
  }
ZZ_TRAMP(0) ZZ_TRAMP(1) ZZ_TRAMP(2) ZZ_TRAMP(3) ZZ_TRAMP(4) ZZ_TRAMP(5) ZZ_TRAMP(6) ZZ_TRAMP(7)
static IMP zz_tramps[] = {(IMP)zz_tramp0, (IMP)zz_tramp1, (IMP)zz_tramp2, (IMP)zz_tramp3, (IMP)zz_tramp4, (IMP)zz_tramp5, (IMP)zz_tramp6, (IMP)zz_tramp7};
static void zz_count_install(Class c, const char *sel) {
  if (zz_sel_n >= 8) return;
  Method m = class_getInstanceMethod(c, sel_registerName(sel));
  if (!m) return;
  zz_sel_name[zz_sel_n] = sel;
  zz_sel_orig[zz_sel_n] = method_setImplementation(m, zz_tramps[zz_sel_n]);
  zz_sel_n++;
}

int zz_cbtrace_install(void) {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> q = [d newCommandQueue];
  id<MTLCommandBuffer> a = [q commandBufferWithUnretainedReferences];
  id<MTLCommandBuffer> b = [q commandBuffer];
  Class ca = [(NSObject *)a class], cb = [(NSObject *)b class];
  id<MTLComputeCommandEncoder> enc = [b computeCommandEncoder];
  Class ce = [(NSObject *)enc class];
  [enc endEncoding];
  id<MTLComputeCommandEncoder> enc2 = [a computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  Class ce2 = [(NSObject *)enc2 class];
  [enc2 endEncoding];
  Method m = class_getInstanceMethod(ca, @selector(commit));
  if (!m) return -1;
  zz_cb_orig = method_setImplementation(m, (IMP)zz_cb_commit);
  zz_set_pso_orig = zz_swizzle(ce, @selector(setComputePipelineState:), (IMP)zz_set_pso);
  zz_dispatch_orig = zz_swizzle(ce, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)zz_dispatch);
  zz_dispatch_tg_orig = zz_swizzle(ce, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)zz_dispatch_tg);
  if (ce2 != ce) {
    zz_swizzle(ce2, @selector(setComputePipelineState:), (IMP)zz_set_pso);
    zz_dispatch2_orig = zz_swizzle(ce2, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)zz_dispatch2);
  }
  if (getenv("INK_ENCCOUNT")) {
    Class cc = ce2 != ce ? ce2 : ce;
    zz_count_install(cc, "memoryBarrierWithScope:");
    zz_count_install(cc, "memoryBarrierWithResources:count:");
    zz_count_install(cc, "setBytes:length:atIndex:");
    zz_count_install(cc, "setBuffer:offset:atIndex:");
    zz_count_install(cc, "useResource:usage:");
    zz_count_install(cc, "waitForFence:");
    zz_count_install(cc, "updateFence:");
    zz_count_install(cc, "setBufferOffset:atIndex:");
  }
  Class dc = [(NSObject *)d class];
  zz_new_fn_orig = zz_swizzle(dc, @selector(newComputePipelineStateWithFunction:error:), (IMP)zz_new_fn);
  zz_new_fn_opt_orig = zz_swizzle(dc, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)zz_new_fn_opt);
  zz_new_desc_orig = zz_swizzle(dc, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)zz_new_desc);
  return (ca == cb ? 1 : 2) + (ce2 == ce ? 0 : 10);
}

double zz_cbtrace_now(void) {
  static mach_timebase_info_data_t tb;
  if (!tb.denom) mach_timebase_info(&tb);
  return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

long zz_cbtrace_count(void) { return zz_cb_n; }

void zz_cbtrace_get(long i, double *s, double *e) {
  *s = zz_cb_start[i % ZZ_CB_RING];
  *e = zz_cb_end[i % ZZ_CB_RING];
}

const char *zz_cbtrace_name(long i) { return zz_cb_names[i % ZZ_CB_RING]; }
