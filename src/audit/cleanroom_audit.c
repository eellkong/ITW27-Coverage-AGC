/* cleanroom_audit.c -- LD_PRELOAD shim logging every open()/openat()/fopen() path.
 *
 * Compiled by reproduce.sh and injected via LD_PRELOAD so that the whole
 * pipeline can be proven to read nothing outside the package directory
 * (acceptance criterion V2).  One line per intercepted call:
 *
 *     CLEANROOM_OPEN <path>
 *
 * The validator then filters interpreter / stdlib / site-packages / system
 * paths and asserts that nothing else was touched.
 *
 * Two robustness measures, both learned the hard way:
 *   1. All real symbols are resolved in a constructor, before main().  Doing it
 *      lazily inside a wrapper recurses, because dlsym() itself may allocate,
 *      and the allocator may call open().
 *   2. record() is re-entrancy guarded, because opening the log file goes
 *      through our own fopen() interposer.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

typedef int (*open_fn)(const char *, int, ...);
typedef int (*openat_fn)(int, const char *, int, ...);
typedef FILE *(*fopen_fn)(const char *, const char *);
typedef int (*access_fn)(const char *, int);

static open_fn   r_open;
static open_fn   r_open64;
static openat_fn r_openat;
static openat_fn r_openat64;
static fopen_fn  r_fopen;
static fopen_fn  r_fopen64;
static access_fn r_access;

static FILE *logf;
static int busy;

__attribute__((constructor)) static void cr_init(void) {
    r_open     = (open_fn)dlsym(RTLD_NEXT, "open");
    r_open64   = (open_fn)dlsym(RTLD_NEXT, "open64");
    r_openat   = (openat_fn)dlsym(RTLD_NEXT, "openat");
    r_openat64 = (openat_fn)dlsym(RTLD_NEXT, "openat64");
    r_fopen    = (fopen_fn)dlsym(RTLD_NEXT, "fopen");
    r_fopen64  = (fopen_fn)dlsym(RTLD_NEXT, "fopen64");
    r_access   = (access_fn)dlsym(RTLD_NEXT, "access");
    /* opened with the REAL fopen: going through the interposer would recurse */
    const char *p = getenv("CLEANROOM_LOG");
    logf = p ? r_fopen(p, "a") : stderr;
    if (logf) setvbuf(logf, NULL, _IOLBF, 0);
}

static void record(const char *fn, const char *path) {
    if (!path || busy || !logf) return;
    busy = 1;
    fprintf(logf, "CLEANROOM_OPEN %s %s\n", fn, path);
    busy = 0;
}

static mode_t mode_of(int flags, va_list ap) {
    if (flags & (O_CREAT | O_TMPFILE)) return va_arg(ap, mode_t);
    return 0;
}

int open(const char *path, int flags, ...) {
    va_list ap; va_start(ap, flags); mode_t m = mode_of(flags, ap); va_end(ap);
    record("open", path);
    return r_open ? r_open(path, flags, m) : -1;
}

int open64(const char *path, int flags, ...) {
    va_list ap; va_start(ap, flags); mode_t m = mode_of(flags, ap); va_end(ap);
    record("open64", path);
    return r_open64 ? r_open64(path, flags, m) : -1;
}

int openat(int dirfd, const char *path, int flags, ...) {
    va_list ap; va_start(ap, flags); mode_t m = mode_of(flags, ap); va_end(ap);
    record("openat", path);
    return r_openat ? r_openat(dirfd, path, flags, m) : -1;
}

int openat64(int dirfd, const char *path, int flags, ...) {
    va_list ap; va_start(ap, flags); mode_t m = mode_of(flags, ap); va_end(ap);
    record("openat64", path);
    return r_openat64 ? r_openat64(dirfd, path, flags, m) : -1;
}

FILE *fopen(const char *path, const char *mode) {
    record("fopen", path);
    return r_fopen ? r_fopen(path, mode) : NULL;
}

FILE *fopen64(const char *path, const char *mode) {
    record("fopen64", path);
    return r_fopen64 ? r_fopen64(path, mode) : NULL;
}

int access(const char *path, int mode) {
    record("access", path);
    return r_access ? r_access(path, mode) : -1;
}