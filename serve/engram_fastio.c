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

#define EIO_ALIGN 4096
#define EIO_MAX_ROW (64 * 1024)
#define EIO_ABI_VERSION 1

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
    if (j->mode == EIO_HYBRID) {
        int r = pread_nowait(j->fd, dst, j->row_bytes, off);
        if (r == 0) return 0;
        if (r < 0) return -r;
        *missed += 1;
        return pread_direct(j->dfd, dst, j->row_bytes, off);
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
void *eio_submit(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
                 int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
                 int urgent) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL || n < 0 || row_bytes <= 0 || row_bytes > EIO_MAX_ROW) return NULL;
    if (dst_stride < row_bytes) return NULL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID) return NULL;
    if (mode != EIO_BUFFERED && dfd < 0) return NULL;
    eio_job *j = (eio_job *)calloc(1, sizeof(eio_job));
    if (j == NULL) return NULL;
    j->offsets = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (j->offsets == NULL) { free(j); return NULL; }
    if (n > 0) memcpy(j->offsets, offsets, (size_t)n * sizeof(int64_t));
    j->fd = fd; j->dfd = dfd; j->mode = mode; j->n = n; j->row_bytes = row_bytes;
    j->dst = dst; j->dst_stride = dst_stride;
    j->batch = batch > 0 ? batch : 16;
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
    pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->mu);
    return j;
}

// Block until the job is finished and free it. With cancel != 0, rows that no thread
// has started yet are skipped (their bytes in `dst` are then undefined). The calling
// thread reads batches itself while it waits. Returns 0, or the first errno. If
// `misses` is not NULL it receives the number of rows that were not in the page cache
// (hybrid mode only).
int eio_wait(void *pool, void *job, int cancel, int64_t *misses) {
    eio_pool *p = (eio_pool *)pool;
    eio_job *j = (eio_job *)job;
    if (j == NULL) return EINVAL;
    pthread_mutex_lock(&p->mu);
    if (cancel) j->cancel = 1;
    while (j->done < j->n) {
        if (p->head == j) {
            run_one_batch(p);  // help with this job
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

// Read n rows and return when they are all in `dst`. Rows are first tried from the
// page cache on the calling thread without blocking (no thread wake-up for a decode
// step whose rows are cached); only the rows that miss go to the pool. In EIO_DIRECT
// mode, and for more than `probe_max` rows, everything goes to the pool.
// Returns 0 or an errno; `misses` (may be NULL) receives the number of pooled rows.
int eio_read(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
             int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
             int64_t probe_max, int64_t *misses) {
    if (misses) *misses = 0;
    if (n <= 0) return 0;
    if (row_bytes <= 0 || row_bytes > EIO_MAX_ROW || dst_stride < row_bytes) return EINVAL;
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
