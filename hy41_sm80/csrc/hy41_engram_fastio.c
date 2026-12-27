// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
//
// hy41_engram_fastio.c: Zero-GIL POSIX C11 pread() gather for Hy4.1-Flash BF16 Engram tables.
//
// Replaces the per-step Python OrderedDict LRU + Python gather loop with direct
// positional pread() into pinned CPU staging buffers, relying on the OS NVMe page
// cache (100+ GiB free host RAM on 2x A100 hosts).
//
// Build (Linux & macOS, zero PyTorch/CUDA headers):
//   gcc -O3 -shared -fPIC -pthread -o hy41_sm80/_hy41_engram_fastio.so hy41_sm80/csrc/hy41_engram_fastio.c

#define _FILE_OFFSET_BITS 64
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define HY41_FASTIO_ABI_VERSION 1
#define HY41_FASTIO_INLINE_MAX 32
#define HY41_FASTIO_MAX_THREADS 16

typedef struct hy41_job {
    int fd;
    int64_t data_offset;
    int64_t vocab_start;
    int64_t vocab_end;
    size_t row_bytes;
    const int64_t *hashes;
    int32_t n_hashes;
    uint8_t *dst_bytes;
    int32_t chunk;
    // Guarded by pool->mu
    int32_t next;
    int32_t done;
    int64_t rows_read;
    int err;
    struct hy41_job *link;
} hy41_job;

typedef struct hy41_pool {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    hy41_job *head;
    hy41_job *tail;
    int nthreads;
    int atfork_registered;
    pthread_t threads[HY41_FASTIO_MAX_THREADS];
} hy41_pool;

static hy41_pool g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .head = NULL,
    .tail = NULL,
    .nthreads = 0,
    .atfork_registered = 0,
};

static void hy41_pool_atfork_child(void) {
    // Re-initialize pool state in forked child process (no worker threads survive fork).
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.work_cv, NULL);
    pthread_cond_init(&g_pool.done_cv, NULL);
    g_pool.head = NULL;
    g_pool.tail = NULL;
    g_pool.nthreads = 0;
}

static inline int pread_full(int fd, uint8_t *dst, size_t len, off_t off) {
    size_t pos = 0;
    while (pos < len) {
        ssize_t r = pread(fd, dst + pos, len - pos, off + (off_t)pos);
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        pos += (size_t)r;
    }
    return 0;
}

static int gather_slice(
    int fd,
    int64_t data_offset,
    int64_t vocab_start,
    int64_t vocab_end,
    size_t row_bytes,
    const int64_t *hashes,
    uint8_t *dst_bytes,
    int32_t lo,
    int32_t hi,
    int64_t *rows_read_out
) {
    int64_t local_read = 0;
    const int64_t rb_i64 = (int64_t)row_bytes;
    for (int32_t i = lo; i < hi; i++) {
        int64_t h = hashes[i];
        uint8_t *row_dst = dst_bytes + (size_t)i * row_bytes;
        if (h < vocab_start || h >= vocab_end) {
            memset(row_dst, 0, row_bytes);
        } else {
            off_t off = (off_t)(data_offset + h * rb_i64);
            int err = pread_full(fd, row_dst, row_bytes, off);
            if (err != 0) {
                if (rows_read_out != NULL) *rows_read_out += local_read;
                return err;
            }
            local_read++;
        }
    }
    if (rows_read_out != NULL) *rows_read_out += local_read;
    return 0;
}

// Remove `j` from the pending job queue if still linked. Called with g_pool.mu held.
static void unlink_job_locked(hy41_job *j) {
    hy41_job *prev = NULL;
    hy41_job *cur = g_pool.head;
    while (cur != NULL) {
        if (cur == j) {
            if (prev != NULL) {
                prev->link = cur->link;
            } else {
                g_pool.head = cur->link;
            }
            if (g_pool.tail == cur) {
                g_pool.tail = prev;
            }
            cur->link = NULL;
            return;
        }
        prev = cur;
        cur = cur->link;
    }
}

// Claim and run one chunk from `j`. Called with g_pool.mu held; returns with g_pool.mu held.
static void run_job_chunk_locked(hy41_job *j) {
    int32_t lo = j->next;
    int32_t hi = lo + j->chunk;
    if (hi > j->n_hashes) hi = j->n_hashes;
    j->next = hi;
    if (hi >= j->n_hashes) {
        unlink_job_locked(j);
    }
    int skip = (j->err != 0);
    pthread_mutex_unlock(&g_pool.mu);

    int err = 0;
    int64_t local_read = 0;
    if (!skip) {
        err = gather_slice(
            j->fd,
            j->data_offset,
            j->vocab_start,
            j->vocab_end,
            j->row_bytes,
            j->hashes,
            j->dst_bytes,
            lo,
            hi,
            &local_read
        );
    }

    pthread_mutex_lock(&g_pool.mu);
    if (err != 0 && j->err == 0) j->err = err;
    j->rows_read += local_read;
    j->done += (hi - lo);
    if (j->done >= j->n_hashes) {
        pthread_cond_broadcast(&g_pool.done_cv);
    }
}

static void *worker_main(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (g_pool.head == NULL) {
            pthread_cond_wait(&g_pool.work_cv, &g_pool.mu);
        }
        hy41_job *j = g_pool.head;
        if (j->next >= j->n_hashes) {
            g_pool.head = j->link;
            if (g_pool.head == NULL) g_pool.tail = NULL;
            j->link = NULL;
            continue;
        }
        run_job_chunk_locked(j);
    }
    return NULL;
}

static void ensure_pool_threads_locked(int want_workers) {
    if (!g_pool.atfork_registered) {
        pthread_atfork(NULL, NULL, hy41_pool_atfork_child);
        g_pool.atfork_registered = 1;
    }
    if (want_workers > HY41_FASTIO_MAX_THREADS) {
        want_workers = HY41_FASTIO_MAX_THREADS;
    }
    while (g_pool.nthreads < want_workers) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, worker_main, NULL) != 0) {
            break;
        }
        pthread_detach(tid);
        g_pool.threads[g_pool.nthreads++] = tid;
    }
}

int hy41_fastio_abi_version(void) {
    return HY41_FASTIO_ABI_VERSION;
}

int hy41_gather_bf16_rows_range(
    int fd,
    int64_t data_offset,
    int64_t num_rows,
    int64_t vocab_start,
    int64_t vocab_end,
    int32_t dim,
    const int64_t *hashes,
    int32_t n_hashes,
    uint16_t *dst_u16,
    int32_t num_threads,
    int64_t *out_rows_read
) {
    if (out_rows_read != NULL) *out_rows_read = 0;
    if (n_hashes <= 0) return 0;
    if (fd < 0 || data_offset < 0 || num_rows < 0 || dim <= 0 ||
        hashes == NULL || dst_u16 == NULL) {
        return EINVAL;
    }

    int64_t v0 = vocab_start < 0 ? 0 : vocab_start;
    int64_t v1 = vocab_end > num_rows ? num_rows : vocab_end;
    size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    uint8_t *dst_bytes = (uint8_t *)dst_u16;

    // Fast path for tiny batches (<= 32 hashes) or single-threaded calls:
    // Zero pthread overhead, zero mutex locks, zero allocations.
    // Decode c=1, k=7 is 8 x 16 = 128 hashes, so lowering to 32 lets it fan out across threads.
    if (n_hashes <= HY41_FASTIO_INLINE_MAX || num_threads <= 1) {
        int64_t local_read = 0;
        int err = gather_slice(
            fd, data_offset, v0, v1, row_bytes, hashes, dst_bytes, 0, n_hashes, &local_read
        );
        if (out_rows_read != NULL) *out_rows_read = local_read;
        return err;
    }

    int target_threads = num_threads;
    if (target_threads > HY41_FASTIO_MAX_THREADS) {
        target_threads = HY41_FASTIO_MAX_THREADS;
    }
    int want_workers = target_threads - 1;
    if (want_workers < 1) want_workers = 1;

    int32_t chunk = n_hashes / (target_threads * 4);
    if (chunk < 16) chunk = 16;
    if (chunk > 64) chunk = 64;

    hy41_job job;
    job.fd = fd;
    job.data_offset = data_offset;
    job.vocab_start = v0;
    job.vocab_end = v1;
    job.row_bytes = row_bytes;
    job.hashes = hashes;
    job.n_hashes = n_hashes;
    job.dst_bytes = dst_bytes;
    job.chunk = chunk;
    job.next = 0;
    job.done = 0;
    job.rows_read = 0;
    job.err = 0;
    job.link = NULL;

    pthread_mutex_lock(&g_pool.mu);
    ensure_pool_threads_locked(want_workers);
    if (g_pool.tail != NULL) {
        g_pool.tail->link = &job;
    } else {
        g_pool.head = &job;
    }
    g_pool.tail = &job;

    int32_t n_chunks = (n_hashes + chunk - 1) / chunk;
    if (n_chunks > g_pool.nthreads) {
        pthread_cond_broadcast(&g_pool.work_cv);
    } else {
        for (int32_t k = 1; k < n_chunks; k++) {
            pthread_cond_signal(&g_pool.work_cv);
        }
    }

    // Calling thread helps execute chunks of its own job until completion.
    while (job.done < job.n_hashes) {
        if (job.next < job.n_hashes) {
            run_job_chunk_locked(&job);
        } else {
            pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
        }
    }

    // Ensure job is unlinked before stack frame exits.
    unlink_job_locked(&job);
    int err = job.err;
    if (out_rows_read != NULL) *out_rows_read = job.rows_read;
    pthread_mutex_unlock(&g_pool.mu);
    return err;
}

int hy41_gather_bf16_rows(
    int fd,
    int64_t data_offset,
    int64_t num_rows,
    int32_t dim,
    const int64_t *hashes,
    int32_t n_hashes,
    uint16_t *dst_u16,
    int32_t num_threads
) {
    return hy41_gather_bf16_rows_range(
        fd,
        data_offset,
        num_rows,
        0,
        num_rows,
        dim,
        hashes,
        n_hashes,
        dst_u16,
        num_threads,
        NULL
    );
}
