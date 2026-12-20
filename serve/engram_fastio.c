// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
//
// engram_fastio: positional row reader for disk-offloaded Engram tables.
//
// The shipped reader (vllm/models/deepseek_v41/common/disk_engram.py) issues two
// posix_fadvise and two preadv calls per row from a Python loop on the worker's main
// thread while the GPU waits. This library reads the same byte ranges from the same
// files with a small pool of native threads, so the Python interpreter lock is not
// held and cold rows are requested from the NVMe many at a time.
//
// It only moves bytes: row i is the `row_bytes` bytes at `offsets[i]` of the file,
// copied to `dst + i * dst_stride`. Nothing is decoded or cached here.
//
// Plain C with a C ABI, loaded through ctypes (ctypes releases the interpreter lock
// around every call). No Python headers, no io_uring (blocked by Docker's default
// seccomp profile), no dependencies beyond libc and pthreads.
//
// Read modes:
//   EIO_BUFFERED  pread through the page cache (what the shipped reader does)
//   EIO_DIRECT    O_DIRECT pread of the aligned blocks holding the row, then memcpy
//   EIO_HYBRID    page-cache probe with RWF_NOWAIT; rows that miss are read O_DIRECT,
//                 so first-touch rows never enter the page cache
//
// ABI 2 (decode-path staging, used only with VLLM_DSV41_ENGRAM_FASTIO_DECODE=1):
//   eio_read(..., par_min)   reads of `par_min` rows or more are probed by the pool
//                            threads instead of one row at a time on the calling thread
//   eio_stage_tables         one call for a small step: per table the sorted unique-row
//                            plan and row map, the scale rows from the RAM plane, and the
//                            weight rows; the tables' reads run in the pool together
// With par_min = 0 and without eio_stage_tables the library does what ABI 1 did.
//
// Build: gcc -O2 -fPIC -shared -pthread -o libengram_fastio.so engram_fastio.c

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#define EIO_BUFFERED 0
#define EIO_DIRECT 1
#define EIO_HYBRID 2
// Internal: page-cache probe, then a blocking buffered read of a row that missed. The
// bytes are those of EIO_BUFFERED; the probe only counts the rows that were not cached.
#define EIO_BUFFERED_PROBE 3

#define EIO_ALIGN 4096
#define EIO_MAX_ROW (64 * 1024)
#define EIO_ABI_VERSION 2

typedef struct eio_job {
    int fd;          // buffered descriptor
    int dfd;         // O_DIRECT descriptor of the same file, or -1
    int mode;
    int64_t *offsets;  // owned copy
    int64_t n;
    int64_t row_bytes;
    uint8_t *dst;
    int64_t dst_stride;
    int64_t batch;   // rows claimed per grab
    // Guarded by the pool mutex.
    int64_t next;    // first unclaimed row
    int64_t done;    // rows finished or skipped
    int cancel;
    int urgent;      // a step is waiting for it (other waiters may help with it)
    int error;       // first errno seen, 0 if none
    int64_t misses;  // rows that needed a blocking or direct read (hybrid/probe only)
    struct eio_job *link;
} eio_job;

typedef struct eio_pool {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    eio_job *head, *tail;   // jobs with unclaimed rows
    int stop;
    int nthreads;
    pthread_t *threads;
} eio_pool;

static __thread uint8_t *tl_buf = NULL;

static uint8_t *aligned_buf(void) {
    if (tl_buf == NULL) {
        void *p = NULL;
        if (posix_memalign(&p, EIO_ALIGN, EIO_MAX_ROW + 2 * EIO_ALIGN) != 0) return NULL;
        tl_buf = (uint8_t *)p;
    }
    return tl_buf;
}

// Read exactly `len` bytes at `off`; 0 on success, errno otherwise (EIO on end of file).
static int pread_full(int fd, uint8_t *dst, int64_t len, int64_t off) {
    int64_t pos = 0;
    while (pos < len) {
        ssize_t r = pread(fd, dst + pos, (size_t)(len - pos), (off_t)(off + pos));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        pos += r;
    }
    return 0;
}

// 0 = whole row came from the page cache; 1 = not cached (or not supported); <0 = -errno.
static int pread_nowait(int fd, uint8_t *dst, int64_t len, int64_t off) {
    struct iovec iov = {dst, (size_t)len};
    ssize_t r = preadv2(fd, &iov, 1, (off_t)off, RWF_NOWAIT);
    if (r == len) return 0;
    if (r < 0 && errno != EAGAIN && errno != EOPNOTSUPP && errno != EINTR) return -errno;
    return 1;
}

static int pread_direct(int dfd, uint8_t *dst, int64_t len, int64_t off) {
    uint8_t *buf = aligned_buf();
    if (buf == NULL) return ENOMEM;
    int64_t a0 = off & ~((int64_t)EIO_ALIGN - 1);
    int64_t need = off + len - a0;                               // bytes needed from a0
    int64_t span = (need + EIO_ALIGN - 1) & ~((int64_t)EIO_ALIGN - 1);
    int64_t pos = 0;
    while (pos < need) {
        // Offset, length and buffer stay block-aligned: a short read only happens at
        // the end of the file, where it still covers `need` or is an error.
        ssize_t r = pread(dfd, buf + pos, (size_t)(span - pos), (off_t)(a0 + pos));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        pos += r;
        if (pos < need && (pos & (EIO_ALIGN - 1)) != 0) return EIO;  // short and unaligned
    }
    memcpy(dst, buf + (off - a0), (size_t)len);
    return 0;
}

static int read_row(const eio_job *j, int64_t i, int *missed) {
    uint8_t *dst = j->dst + i * j->dst_stride;
    int64_t off = j->offsets[i];
    if (j->mode == EIO_DIRECT) return pread_direct(j->dfd, dst, j->row_bytes, off);
    if (j->mode == EIO_HYBRID || j->mode == EIO_BUFFERED_PROBE) {
        int r = pread_nowait(j->fd, dst, j->row_bytes, off);
        if (r == 0) return 0;
        if (r < 0) return -r;
        *missed += 1;
        if (j->mode == EIO_HYBRID) return pread_direct(j->dfd, dst, j->row_bytes, off);
    }
    return pread_full(j->fd, dst, j->row_bytes, off);
}

// Claim and run one batch of the job at the head of the queue. Called with the mutex
// held; returns with it held. Returns 0 if there was nothing to claim.
static int run_one_batch(eio_pool *p) {
    eio_job *j = p->head;
    if (j == NULL) return 0;
    int64_t lo = j->next;
    int64_t hi = lo + j->batch;
    if (hi > j->n) hi = j->n;
    j->next = hi;
    if (hi >= j->n) {  // fully claimed: unlink
        p->head = j->link;
        if (p->head == NULL) p->tail = NULL;
        j->link = NULL;
    }
    int skip = j->cancel || j->error;
    pthread_mutex_unlock(&p->mu);
    int err = 0, missed = 0;
    if (!skip) {
        for (int64_t i = lo; i < hi; i++) {
            err = read_row(j, i, &missed);
            if (err) break;
        }
    }
    pthread_mutex_lock(&p->mu);
    if (err && !j->error) j->error = err;
    j->misses += missed;
    j->done += hi - lo;
    if (j->done >= j->n) pthread_cond_broadcast(&p->done_cv);
    return 1;
}

static void *worker_main(void *arg) {
    eio_pool *p = (eio_pool *)arg;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->head == NULL) pthread_cond_wait(&p->work_cv, &p->mu);
        if (p->stop) break;
        run_one_batch(p);
    }
    pthread_mutex_unlock(&p->mu);
    free(tl_buf);
    tl_buf = NULL;
    return NULL;
}

int eio_abi_version(void) { return EIO_ABI_VERSION; }

void *eio_pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    eio_pool *p = (eio_pool *)calloc(1, sizeof(eio_pool));
    if (p == NULL) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->work_cv, NULL);
    pthread_cond_init(&p->done_cv, NULL);
    p->threads = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    if (p->threads == NULL) { free(p); return NULL; }
    for (int i = 0; i < nthreads; i++) {
        if (pthread_create(&p->threads[i], NULL, worker_main, p) != 0) break;
        p->nthreads++;
    }
    return p;
}

int eio_pool_threads(void *pool) { return ((eio_pool *)pool)->nthreads; }

// Stops the workers. Every job must have been waited for (eio_wait) before this.
void eio_pool_destroy(void *pool) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return;
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nthreads; i++) pthread_join(p->threads[i], NULL);
    free(p->threads);
    free(p);
}

// Queue a read of n rows and return at once. `dst` must stay valid until eio_wait
// returns; `offsets` is copied. An urgent job goes to the front of the queue (a step
// that is waiting for its rows must not sit behind a read-ahead for the next step).
// Returns NULL on a bad argument or out of memory.
// `wake_all` = 0 wakes one thread per batch (minus the batch the waiting caller runs
// itself) instead of the whole pool: a small urgent job does not send 32 threads to the
// mutex for nine batches.
static void *submit_job(eio_pool *p, int fd, int dfd, int mode, const int64_t *offsets,
                        int64_t n, int64_t row_bytes, uint8_t *dst, int64_t dst_stride,
                        int64_t batch, int urgent, int wake_all) {
    if (p == NULL || n < 0 || row_bytes <= 0 || row_bytes > EIO_MAX_ROW) return NULL;
    if (dst_stride < row_bytes) return NULL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID &&
        mode != EIO_BUFFERED_PROBE) return NULL;
    if ((mode == EIO_DIRECT || mode == EIO_HYBRID) && dfd < 0) return NULL;
    eio_job *j = (eio_job *)calloc(1, sizeof(eio_job));
    if (j == NULL) return NULL;
    j->offsets = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (j->offsets == NULL) { free(j); return NULL; }
    if (n > 0) memcpy(j->offsets, offsets, (size_t)n * sizeof(int64_t));
    j->fd = fd; j->dfd = dfd; j->mode = mode; j->n = n; j->row_bytes = row_bytes;
    j->dst = dst; j->dst_stride = dst_stride;
    j->batch = batch > 0 ? batch : 16;
    j->urgent = urgent ? 1 : 0;
    if (n == 0) return j;
    pthread_mutex_lock(&p->mu);
    if (urgent) {
        j->link = p->head;
        p->head = j;
        if (p->tail == NULL) p->tail = j;
    } else {
        if (p->tail) p->tail->link = j; else p->head = j;
        p->tail = j;
    }
    int64_t batches = (n + j->batch - 1) / j->batch;
    if (wake_all || batches > p->nthreads) {
        pthread_cond_broadcast(&p->work_cv);
    } else {
        for (int64_t i = 1; i < batches; i++) pthread_cond_signal(&p->work_cv);
    }
    pthread_mutex_unlock(&p->mu);
    return j;
}

void *eio_submit(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
                 int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
                 int urgent) {
    if (mode == EIO_BUFFERED_PROBE) return NULL;   // internal mode
    return submit_job((eio_pool *)pool, fd, dfd, mode, offsets, n, row_bytes, dst, dst_stride,
                      batch, urgent, 1);
}

// Block until the job is finished and free it. With cancel != 0, rows that no thread
// has started yet are skipped (their bytes in `dst` are then undefined). The calling
// thread reads batches itself while it waits. Returns 0, or the first errno. If
// `misses` is not NULL it receives the number of rows that were not in the page cache
// (hybrid mode only).
static int wait_job(eio_pool *p, eio_job *j, int cancel, int64_t *misses, int help_urgent) {
    if (j == NULL) return EINVAL;
    pthread_mutex_lock(&p->mu);
    if (cancel) j->cancel = 1;
    while (j->done < j->n) {
        // Help with this job; with `help_urgent` also with another urgent job at the
        // head of the queue (the other table of the same step), never with a read-ahead.
        if (p->head == j || (help_urgent && p->head != NULL && p->head->urgent)) {
            run_one_batch(p);
        } else {
            pthread_cond_wait(&p->done_cv, &p->mu);
        }
    }
    int err = j->error;
    if (misses) *misses = j->misses;
    pthread_mutex_unlock(&p->mu);
    free(j->offsets);
    free(j);
    return err;
}

int eio_wait(void *pool, void *job, int cancel, int64_t *misses) {
    return wait_job((eio_pool *)pool, (eio_job *)job, cancel, misses, 0);
}

// Read n rows and return when they are all in `dst`. Rows are first tried from the
// page cache on the calling thread without blocking (no thread wake-up for a decode
// step whose rows are cached); only the rows that miss go to the pool. In EIO_DIRECT
// mode, and for more than `probe_max` rows, everything goes to the pool. With
// `par_min` > 0, a read of `par_min` rows or more (up to `probe_max`) is probed by the
// pool threads, each row falling back to a blocking read on its own thread, and
// `misses` still counts the rows that were not cached.
// Returns 0 or an errno; `misses` (may be NULL) receives the number of pooled rows.
int eio_read(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
             int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
             int64_t probe_max, int64_t par_min, int64_t *misses) {
    if (misses) *misses = 0;
    if (n <= 0) return 0;
    if (row_bytes <= 0 || row_bytes > EIO_MAX_ROW || dst_stride < row_bytes) return EINVAL;
    if (par_min > 0 && n >= par_min && n <= probe_max && mode != EIO_DIRECT) {
        int job_mode = mode == EIO_BUFFERED ? EIO_BUFFERED_PROBE : mode;
        void *j = submit_job((eio_pool *)pool, fd, dfd, job_mode, offsets, n, row_bytes, dst,
                             dst_stride, batch, 1, 0);
        if (j == NULL) return EINVAL;
        return wait_job((eio_pool *)pool, (eio_job *)j, 0, misses, 0);
    }
    if (mode == EIO_DIRECT || n > probe_max) {
        void *j = eio_submit(pool, fd, dfd, mode, offsets, n, row_bytes, dst, dst_stride, batch, 1);
        if (j == NULL) return EINVAL;
        return eio_wait(pool, j, 0, mode == EIO_HYBRID ? misses : NULL);
    }
    int64_t *miss_idx = (int64_t *)malloc((size_t)n * 2 * sizeof(int64_t));
    if (miss_idx == NULL) return ENOMEM;
    int64_t *miss_off = miss_idx + n;
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++) {
        int r = pread_nowait(fd, dst + i * dst_stride, row_bytes, offsets[i]);
        if (r < 0) { free(miss_idx); return -r; }
        if (r > 0) { miss_idx[m] = i; miss_off[m] = offsets[i]; m++; }
    }
    int err = 0;
    if (m > 0) {
        // Misses land in a compact scratch block, then move to their rows.
        uint8_t *scratch = (uint8_t *)malloc((size_t)(m * row_bytes));
        if (scratch == NULL) { free(miss_idx); return ENOMEM; }
        int sub_mode = mode == EIO_HYBRID ? EIO_DIRECT : EIO_BUFFERED;
        void *j = eio_submit(pool, fd, dfd, sub_mode, miss_off, m, row_bytes, scratch,
                             row_bytes, batch < 4 ? batch : 4, 1);
        err = j ? eio_wait(pool, j, 0, NULL) : EINVAL;
        if (!err) {
            for (int64_t k = 0; k < m; k++) {
                memcpy(dst + miss_idx[k] * dst_stride, scratch + k * row_bytes, (size_t)row_bytes);
            }
        }
        free(scratch);
    }
    if (misses) *misses = m;
    free(miss_idx);
    return err;
}

// dst[dst_idx[k]] = src[src_idx[k]] for k < n (row copies between two host tables).
void eio_gather(uint8_t *dst, int64_t dst_stride, const int64_t *dst_idx, const uint8_t *src,
                int64_t src_stride, const int64_t *src_idx, int64_t n, int64_t row_bytes) {
    for (int64_t k = 0; k < n; k++) {
        memcpy(dst + dst_idx[k] * dst_stride, src + src_idx[k] * src_stride, (size_t)row_bytes);
    }
}

// ---- decode-path staging (ABI 2) ----------------------------------------------------

// One Engram table of a step. The caller fills everything above the "out" line once
// (the pointers are into buffers that live as long as the stager) and reads the two
// counters after each call.
typedef struct eio_table {
    const int32_t *ids;      // hash ids of this table: token t, head h at ids[t * ids_row_stride/4 + h]
    int64_t ids_row_stride;  // bytes from one token's ids to the next token's
    const uint8_t *scale;    // RAM scale plane: row r at scale + (r - row0) * scale_bytes
    int64_t scale_bytes;
    int64_t row0;            // first owned row id (and first row of the scale plane)
    int64_t row_end;         // one past the last owned row id
    int64_t w_base;          // file offset of weight row 0
    int64_t w_bytes;
    uint8_t *dst_w;          // weight row k of the plan at dst_w + k * dst_w_stride
    int64_t dst_w_stride;
    uint8_t *dst_s;          // scale row k at dst_s + k * dst_s_stride
    int64_t dst_s_stride;
    int32_t *row_map;        // [tokens * heads]: index into the plan, -1 if not owned
    int64_t *unique;         // [tokens * heads] capacity: sorted distinct owned row ids
    int32_t fd;              // buffered descriptor of the weight file
    int32_t dfd;             // O_DIRECT descriptor, or -1
    // out
    int64_t num_unique;
    int64_t misses;          // weight rows that were not in the page cache
} eio_table;

int eio_table_size(void) { return (int)sizeof(eio_table); }

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

// The plan of `DiskOffloadEngramTable.prepare_unique_plan`: the sorted distinct ids of
// the owned slots (row0 <= id < row_end, head < valid_heads) and, per slot in
// (token, head) order, the index of its id in that list or -1. `keys` is scratch of
// tokens * heads entries. Returns the number of distinct ids.
static int64_t unique_plan(const eio_table *t, int64_t tokens, int64_t heads,
                           int64_t valid_heads, int64_t *keys) {
    int64_t m = 0;
    for (int64_t tok = 0; tok < tokens; tok++) {
        const int32_t *row = (const int32_t *)((const uint8_t *)t->ids + tok * t->ids_row_stride);
        for (int64_t h = 0; h < heads; h++) {
            int64_t slot = tok * heads + h;
            int64_t id = row[h];
            if (h < valid_heads && id >= t->row0 && id < t->row_end) {
                keys[m++] = (id << 32) | slot;     // ids are non-negative here
            } else {
                t->row_map[slot] = -1;
            }
        }
    }
    if (m > 1) qsort(keys, (size_t)m, sizeof(int64_t), cmp_i64);
    int64_t u = 0;
    for (int64_t k = 0; k < m; k++) {
        int64_t id = keys[k] >> 32;
        if (u == 0 || t->unique[u - 1] != id) t->unique[u++] = id;
        t->row_map[keys[k] & 0xffffffffLL] = (int32_t)(u - 1);
    }
    return u;
}

// Stage the host half of one small step for `ntables` tables: plan, scale rows, weight
// rows. Reads of `par_min` rows or more go to the pool as urgent jobs, all tables at
// once, and the calling thread helps; smaller reads are probed on the calling thread
// as eio_read does. Only whole rows are written, and only rows 0 .. num_unique - 1 of
// each destination. Returns 0 or an errno (the destinations are then undefined).
int eio_stage_tables(void *pool, eio_table *tables, int ntables, int64_t tokens, int64_t heads,
                     int64_t valid_heads, int mode, int64_t batch, int64_t par_min) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL || tables == NULL || ntables < 1 || ntables > 8) return EINVAL;
    if (tokens < 0 || heads < 1 || heads > 4096 || tokens > (1 << 20)) return EINVAL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID) return EINVAL;
    int64_t slots = tokens * heads;
    for (int i = 0; i < ntables; i++) { tables[i].num_unique = 0; tables[i].misses = 0; }
    if (slots == 0) return 0;
    int64_t *scratch = (int64_t *)malloc((size_t)slots * 2 * sizeof(int64_t));
    if (scratch == NULL) return ENOMEM;
    int64_t *keys = scratch, *offsets = scratch + slots;
    void *jobs[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    int err = 0;
    for (int i = 0; i < ntables && !err; i++) {
        eio_table *t = &tables[i];
        if (t->w_bytes <= 0 || t->w_bytes > EIO_MAX_ROW || t->dst_w_stride < t->w_bytes ||
            t->scale == NULL || t->scale_bytes <= 0 || t->dst_s_stride < t->scale_bytes ||
            t->row0 < 0 || t->row_end > 0x7fffffffLL) {
            err = EINVAL;
            break;
        }
        int64_t u = unique_plan(t, tokens, heads, valid_heads, keys);
        t->num_unique = u;
        for (int64_t k = 0; k < u; k++) {
            memcpy(t->dst_s + k * t->dst_s_stride,
                   t->scale + (t->unique[k] - t->row0) * t->scale_bytes, (size_t)t->scale_bytes);
            offsets[k] = t->w_base + t->unique[k] * t->w_bytes;
        }
        if (u == 0) continue;
        if (mode == EIO_DIRECT || (par_min > 0 && u >= par_min)) {
            int job_mode = mode == EIO_BUFFERED ? EIO_BUFFERED_PROBE : mode;
            jobs[i] = submit_job(p, t->fd, t->dfd, job_mode, offsets, u, t->w_bytes, t->dst_w,
                                 t->dst_w_stride, batch, 1, 0);     // copies the offsets
            if (jobs[i] == NULL) err = EINVAL;
        } else {
            err = eio_read(pool, t->fd, t->dfd, mode, offsets, u, t->w_bytes, t->dst_w,
                           t->dst_w_stride, batch, u, 0, &t->misses);
        }
    }
    for (int i = 0; i < ntables; i++) {      // every submitted job is waited for, also on error
        if (jobs[i] == NULL) continue;
        int e = wait_job(p, (eio_job *)jobs[i], 0, &tables[i].misses, 1);
        if (e && !err) err = e;
    }
    free(scratch);
    return err;
}
