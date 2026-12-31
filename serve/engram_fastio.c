// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
//
// engram_fastio: positional row reader + optional THP 4-way Clock/LRU row cache
// for disk-offloaded Engram tables (FP8, MXFP4, and FITQ 2.0 int8row).
//
// The shipped reader (vllm/models/deepseek_v41/common/disk_engram.py) issues two
// posix_fadvise and two preadv calls per row from a Python loop on the worker's main
// thread while the GPU waits. This library reads the same byte ranges from the same
// files with a small pool of native threads, so the Python interpreter lock is not
// held and cold rows are requested from the NVMe many at a time.
//
// It only moves bytes: row i is the `row_bytes` bytes at `offsets[i]` of the file,
// copied to `dst + i * dst_stride`. Nothing is decoded here.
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
//
// ABI 3 (compact 4-way THP Clock/LRU RAM row cache):
//   eio_cache_create         allocates a lock-striped 4-way set-associative row cache
//                            backed by anonymous mmap (+ MADV_HUGEPAGE on Linux):
//                            ~261 B/row for 256-byte rows (~15.5x denser than 4 KiB OS
//                            page cache, zero duplicate storage across disjoint TP ranks).
//   eio_cache_destroy        destroys the cache and unmaps its slabs.
//   eio_cache_stats          returns [capacity_rows, filled_rows, hits, misses, evictions].
//   eio_cache_preload        populates the cache in parallel without a host staging dst.
//   eio_read_cached          cache-aware row read (inline probe + miss-only pool submit
//                            for small steps; parallel pooled probe+fill for prefill).
//   eio_submit_cached        cache-aware async read (for prefill read-ahead).
//   eio_table.cache          optional cache handle in eio_stage_tables (NULL = ABI 2).
//
// Build: gcc -O2 -Wall -Wextra -Werror -fPIC -shared -pthread -o libengram_fastio.so engram_fastio.c

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#define EIO_BUFFERED 0
#define EIO_DIRECT 1
#define EIO_HYBRID 2
// Internal: page-cache probe, then a blocking buffered read of a row that missed. The
// bytes are those of EIO_BUFFERED; the probe only counts the rows that were not cached.
#define EIO_BUFFERED_PROBE 3

#define EIO_ALIGN 4096
#define EIO_HUGE_ALIGN (2 * 1024 * 1024)
#define EIO_MAX_ROW (64 * 1024)
#define EIO_ABI_VERSION 3

#define EIO_CACHE_WAYS 4
#define EIO_CACHE_STRIPES 4096
#define EIO_CACHE_EMPTY (-1)
#define EIO_CACHE_INLINE_MAX 1024
#define EIO_DEFAULT_RA_MAX_THREADS 8

// ---- 4-way set-associative scan-resistant 2-bit LFU-Clock row cache (ABI 3) ---------

typedef struct eio_cache_set {
    int32_t keys[EIO_CACHE_WAYS];   // 16 bytes; -1 = empty
    uint8_t freq_bits;              // 4 ways x 2-bit saturating frequency (0..3)
    uint8_t hand;                   // clock hand 0..3
    uint16_t _pad;                  // 20 bytes/set = 5 bytes overhead per cached row
} eio_cache_set;

static inline unsigned eio_get_freq(const eio_cache_set *set, int w) {
    return ((unsigned)set->freq_bits >> (w * 2)) & 3u;
}

static inline void eio_set_freq(eio_cache_set *set, int w, unsigned val) {
    unsigned shift = (unsigned)(w * 2);
    set->freq_bits = (uint8_t)((set->freq_bits & ~(3u << shift)) | ((val & 3u) << shift));
}

typedef struct eio_cache {
    uint64_t n_sets;
    int64_t row_bytes;
    int64_t capacity;
    eio_cache_set *meta;
    size_t meta_mmap_bytes;
    uint8_t *data;
    size_t data_mmap_bytes;
    pthread_mutex_t stripes[EIO_CACHE_STRIPES];
    int64_t filled;
    int64_t hits;
    int64_t misses;
    int64_t evictions;
} eio_cache;

static inline size_t align_up_size(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

static inline uint64_t eio_hash_row(int64_t row_id, uint64_t n_sets) {
    uint64_t x = (uint64_t)row_id;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Lemire FastRange: uniform reduction to [0, n_sets) without integer division.
    return (uint64_t)(((__uint128_t)x * (__uint128_t)n_sets) >> 64);
}

// Look up `row_id` in cache. If `dst != NULL`, copies `row_bytes` into `dst` under the
// stripe lock so concurrent evictions can never tear the row. Returns 1 on hit, 0 on miss.
static int cache_lookup(eio_cache *c, int64_t row_id, uint8_t *dst) {
    if (row_id < 0 || row_id > (int64_t)INT32_MAX) return 0;
    int32_t key = (int32_t)row_id;
    uint64_t s = eio_hash_row(row_id, c->n_sets);
    pthread_mutex_t *mu = &c->stripes[s & (EIO_CACHE_STRIPES - 1)];
    eio_cache_set *set = &c->meta[s];
    int found = 0;
    pthread_mutex_lock(mu);
    for (int w = 0; w < EIO_CACHE_WAYS; w++) {
        if (set->keys[w] == key) {
            if (dst != NULL) {
                size_t slot = (size_t)s * EIO_CACHE_WAYS + (size_t)w;
                memcpy(dst, c->data + slot * (size_t)c->row_bytes, (size_t)c->row_bytes);
            }
            unsigned f = eio_get_freq(set, w);
            if (f < 3u) eio_set_freq(set, w, f + 1u);
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(mu);
    if (found) {
        __atomic_fetch_add(&c->hits, 1, __ATOMIC_RELAXED);
    } else {
        __atomic_fetch_add(&c->misses, 1, __ATOMIC_RELAXED);
    }
    return found;
}

// Insert `src` (`row_bytes`) for `row_id` into cache using 4-way 2-bit LFU-Clock.
static void cache_insert(eio_cache *c, int64_t row_id, const uint8_t *src) {
    if (row_id < 0 || row_id > (int64_t)INT32_MAX) return;
    int32_t key = (int32_t)row_id;
    uint64_t s = eio_hash_row(row_id, c->n_sets);
    pthread_mutex_t *mu = &c->stripes[s & (EIO_CACHE_STRIPES - 1)];
    eio_cache_set *set = &c->meta[s];
    int was_empty = 0;
    int evicted = 0;
    pthread_mutex_lock(mu);
    // Avoid inserting a duplicate if another thread fetched the same row concurrently.
    for (int w = 0; w < EIO_CACHE_WAYS; w++) {
        if (set->keys[w] == key) {
            unsigned f = eio_get_freq(set, w);
            if (f < 3u) eio_set_freq(set, w, f + 1u);
            pthread_mutex_unlock(mu);
            return;
        }
    }
    int victim = -1;
    for (int w = 0; w < EIO_CACHE_WAYS; w++) {
        if (set->keys[w] == EIO_CACHE_EMPTY) {
            victim = w;
            was_empty = 1;
            break;
        }
    }
    if (victim < 0) {
        uint8_t h = set->hand & 3u;
        // Pass 1: prefer any probationary freq==0 slot without aging hot ways.
        for (int i = 0; i < EIO_CACHE_WAYS; i++) {
            uint8_t w = (uint8_t)((h + (uint8_t)i) & 3u);
            if (eio_get_freq(set, (int)w) == 0u) {
                victim = (int)w;
                set->hand = (uint8_t)((w + 1u) & 3u);
                break;
            }
        }
        // Pass 2: all 4 ways are hot (freq >= 1); run aging Clock sweep.
        if (victim < 0) {
            for (;;) {
                unsigned f = eio_get_freq(set, (int)h);
                if (f == 0u) break;
                eio_set_freq(set, (int)h, f - 1u);
                h = (uint8_t)((h + 1u) & 3u);
            }
            victim = (int)h;
            set->hand = (uint8_t)((h + 1u) & 3u);
        }
        evicted = 1;
    }
    size_t slot = (size_t)s * EIO_CACHE_WAYS + (size_t)victim;
    memcpy(c->data + slot * (size_t)c->row_bytes, src, (size_t)c->row_bytes);
    set->keys[victim] = key;
    // Admit new rows at probationary freq=0 so one-hit cold scans never evict hot
    // (freq=1..3) rows; a second touch promotes the row to freq=1 (up to 3).
    eio_set_freq(set, victim, 0u);
    pthread_mutex_unlock(mu);
    if (was_empty) {
        __atomic_fetch_add(&c->filled, 1, __ATOMIC_RELAXED);
    } else if (evicted) {
        __atomic_fetch_add(&c->evictions, 1, __ATOMIC_RELAXED);
    }
}

// Export up to `max_ids` cached row IDs whose frequency counter >= `min_freq` (0..3).
// Non-blocking snapshot for cross-restart warm preload.
int64_t eio_cache_export_hot(void *cache, int32_t *out_ids, int64_t max_ids, int min_freq) {
    eio_cache *c = (eio_cache *)cache;
    if (c == NULL || out_ids == NULL || max_ids <= 0) return 0;
    unsigned mf = min_freq < 0 ? 0u : (min_freq > 3 ? 3u : (unsigned)min_freq);
    int64_t count = 0;
    for (uint64_t s = 0; s < c->n_sets && count < max_ids; s++) {
        const eio_cache_set *set = &c->meta[s];
        uint8_t fb = set->freq_bits;
        for (int w = 0; w < EIO_CACHE_WAYS && count < max_ids; w++) {
            int32_t k = set->keys[w];
            if (k != EIO_CACHE_EMPTY && (((unsigned)fb >> (w * 2)) & 3u) >= mf) {
                out_ids[count++] = k;
            }
        }
    }
    return count;
}

void *eio_cache_create(int64_t max_bytes, int64_t row_bytes) {
    if (max_bytes <= 0 || row_bytes <= 0 || row_bytes > EIO_MAX_ROW) return NULL;
    uint64_t bytes_per_set = (uint64_t)sizeof(eio_cache_set) +
                             (uint64_t)EIO_CACHE_WAYS * (uint64_t)row_bytes;
    uint64_t n_sets = (uint64_t)max_bytes / bytes_per_set;
    if (n_sets < 1) return NULL;
    // Cap so capacity fits comfortably in int64_t and size_t.
    if (n_sets > (uint64_t)INT64_MAX / (uint64_t)EIO_CACHE_WAYS) return NULL;

    size_t meta_raw = (size_t)n_sets * sizeof(eio_cache_set);
    size_t data_raw = (size_t)n_sets * (size_t)EIO_CACHE_WAYS * (size_t)row_bytes;
    size_t meta_bytes = align_up_size(meta_raw, EIO_ALIGN);
    size_t data_bytes = align_up_size(data_raw, EIO_HUGE_ALIGN);

    eio_cache *c = (eio_cache *)calloc(1, sizeof(eio_cache));
    if (c == NULL) return NULL;
    c->n_sets = n_sets;
    c->row_bytes = row_bytes;
    c->capacity = (int64_t)(n_sets * (uint64_t)EIO_CACHE_WAYS);
    c->meta_mmap_bytes = meta_bytes;
    c->data_mmap_bytes = data_bytes;

    void *mp = mmap(NULL, meta_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp == MAP_FAILED) {
        free(c);
        return NULL;
    }
    void *dp = mmap(NULL, data_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dp == MAP_FAILED) {
        munmap(mp, meta_bytes);
        free(c);
        return NULL;
    }
#ifdef MADV_NOHUGEPAGE
    // Avoid synchronous 2 MiB THP compaction storms when random-hashed cold rows
    // fault pages across a multi-dozen-GiB cache alongside warm file page cache.
    (void)madvise(mp, meta_bytes, MADV_NOHUGEPAGE);
    (void)madvise(dp, data_bytes, MADV_NOHUGEPAGE);
#endif
    c->meta = (eio_cache_set *)mp;
    c->data = (uint8_t *)dp;
    // Initialize all keys to EIO_CACHE_EMPTY (-1); ref_mask and hand start at 0
    // (anonymous mmap is zero-filled, so only keys need setting).
    for (uint64_t s = 0; s < n_sets; s++) {
        c->meta[s].keys[0] = EIO_CACHE_EMPTY;
        c->meta[s].keys[1] = EIO_CACHE_EMPTY;
        c->meta[s].keys[2] = EIO_CACHE_EMPTY;
        c->meta[s].keys[3] = EIO_CACHE_EMPTY;
    }
    for (int i = 0; i < EIO_CACHE_STRIPES; i++) {
        pthread_mutex_init(&c->stripes[i], NULL);
    }
    return c;
}

void eio_cache_destroy(void *cache) {
    eio_cache *c = (eio_cache *)cache;
    if (c == NULL) return;
    for (int i = 0; i < EIO_CACHE_STRIPES; i++) {
        pthread_mutex_destroy(&c->stripes[i]);
    }
    if (c->data != NULL) munmap(c->data, c->data_mmap_bytes);
    if (c->meta != NULL) munmap(c->meta, c->meta_mmap_bytes);
    free(c);
}

void eio_cache_stats(void *cache, int64_t *out_stats) {
    if (out_stats == NULL) return;
    eio_cache *c = (eio_cache *)cache;
    if (c == NULL) {
        for (int i = 0; i < 5; i++) out_stats[i] = 0;
        return;
    }
    out_stats[0] = c->capacity;
    out_stats[1] = __atomic_load_n(&c->filled, __ATOMIC_RELAXED);
    out_stats[2] = __atomic_load_n(&c->hits, __ATOMIC_RELAXED);
    out_stats[3] = __atomic_load_n(&c->misses, __ATOMIC_RELAXED);
    out_stats[4] = __atomic_load_n(&c->evictions, __ATOMIC_RELAXED);
}

// ---- Thread pool & positioned I/O ---------------------------------------------------

typedef struct eio_range {
    int64_t lo;
    int64_t hi;
    struct eio_range *next;
} eio_range;

typedef struct eio_job {
    int fd;                // buffered descriptor
    int dfd;               // O_DIRECT descriptor of the same file, or -1
    int mode;
    eio_cache *cache;      // optional ABI 3 row cache
    int miss_only;         // 1 = caller already probed cache; read + insert directly
    int64_t *row_ids;      // owned copy when cache != NULL, else NULL
    int64_t *offsets;      // owned copy
    int64_t *dst_indices;  // optional owned scatter indices into dst, or NULL
    int64_t n;
    int64_t row_bytes;
    uint8_t *dst;          // NULL allowed only for cache preload
    int64_t dst_stride;
    int64_t batch;         // rows claimed per grab
    // Guarded by the pool mutex (cancel also read atomically inside batch loop).
    int64_t next;          // first unclaimed row
    int64_t done;          // rows finished or skipped
    int cancel;
    int urgent;            // a step is waiting for it (other waiters may help with it)
    int urgent_counted;    // 1 while this job holds an urgent_pending reference
    int in_queue;          // 1 while linked in pool->head..pool->tail
    int error;             // first errno seen, 0 if none
    int64_t misses;        // rows that missed cache / page cache
    eio_range *retry_head; // preempted read-ahead row slices awaiting resume
    struct eio_job *link;
} eio_job;

typedef struct eio_pool {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    eio_job *head, *tail;   // jobs with unclaimed rows
    int stop;
    int nthreads;
    int ra_max_threads;     // max concurrent workers running urgent==0 read-ahead
    int ra_active;          // currently running urgent==0 worker batches (guarded by mu)
    int ra_peak_active;     // high-water mark of ra_active (guarded by mu)
    int urgent_pending;     // atomic count of active/queued urgent==1 jobs
    int64_t ra_preemptions; // atomic count of read-ahead batches yielded to urgent I/O
    pthread_t *threads;
} eio_pool;

static __thread uint8_t *tl_buf = NULL;
static __thread uint8_t *tl_row_buf = NULL;

static uint8_t *aligned_buf(void) {
    if (tl_buf == NULL) {
        void *p = NULL;
        if (posix_memalign(&p, EIO_ALIGN, EIO_MAX_ROW + 2 * EIO_ALIGN) != 0) return NULL;
        tl_buf = (uint8_t *)p;
    }
    return tl_buf;
}

static uint8_t *scratch_row_buf(void) {
    if (tl_row_buf == NULL) {
        tl_row_buf = (uint8_t *)malloc(EIO_MAX_ROW);
    }
    return tl_row_buf;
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

static int read_row_disk(const eio_job *j, uint8_t *dst, int64_t off, int *missed) {
    if (j->mode == EIO_DIRECT) return pread_direct(j->dfd, dst, j->row_bytes, off);
    if (j->mode == EIO_HYBRID || j->mode == EIO_BUFFERED_PROBE) {
        int r = pread_nowait(j->fd, dst, j->row_bytes, off);
        if (r == 0) return 0;
        if (r < 0) return -r;
        if (missed) *missed += 1;
        if (j->mode == EIO_HYBRID) return pread_direct(j->dfd, dst, j->row_bytes, off);
    }
    return pread_full(j->fd, dst, j->row_bytes, off);
}

static int read_row(const eio_job *j, int64_t i, int *missed) {
    uint8_t *dst = NULL;
    if (j->dst != NULL) {
        int64_t dst_row = j->dst_indices ? j->dst_indices[i] : i;
        dst = j->dst + dst_row * j->dst_stride;
    }
    int64_t off = j->offsets[i];
    if (j->cache != NULL && j->row_ids != NULL) {
        int64_t rid = j->row_ids[i];
        if (!j->miss_only) {
            if (cache_lookup(j->cache, rid, dst)) return 0;
            *missed += 1;
        }
        uint8_t *target = dst;
        if (target == NULL) {
            target = scratch_row_buf();
            if (target == NULL) return ENOMEM;
        }
        int err = read_row_disk(j, target, off, NULL);
        if (err == 0) cache_insert(j->cache, rid, target);
        return err;
    }
    return read_row_disk(j, dst, off, missed);
}

static void enqueue_job(eio_pool *p, eio_job *j) {
    if (j->in_queue) return;
    j->in_queue = 1;
    if (j->urgent) {
        j->link = p->head;
        p->head = j;
        if (p->tail == NULL) p->tail = j;
    } else {
        j->link = NULL;
        if (p->tail) p->tail->link = j; else p->head = j;
        p->tail = j;
    }
}

static void unlink_job(eio_pool *p, eio_job *j) {
    if (!j->in_queue) return;
    eio_job *prev = NULL, *cur = p->head;
    while (cur != NULL && cur != j) {
        prev = cur;
        cur = cur->link;
    }
    if (cur == j) {
        if (prev != NULL) prev->link = j->link; else p->head = j->link;
        if (p->tail == j) p->tail = prev;
    }
    j->link = NULL;
    j->in_queue = 0;
}

static void finish_urgent_if_done(eio_pool *p, eio_job *j) {
    if (j->done >= j->n && j->urgent_counted) {
        j->urgent_counted = 0;
        int prev = __atomic_fetch_sub(&p->urgent_pending, 1, __ATOMIC_ACQ_REL);
        if (prev == 1 && p->head != NULL) {
            pthread_cond_broadcast(&p->work_cv);
        }
    }
}

static int worker_can_run(eio_pool *p) {
    if (p->head == NULL) return 0;
    if (p->head->urgent) return 1;
    return p->ra_active < p->ra_max_threads &&
           __atomic_load_n(&p->urgent_pending, __ATOMIC_ACQUIRE) == 0;
}

// Claim and run one batch of the job at the head of the queue. Called with the mutex
// held; returns with it held. Returns 0 if there was nothing to claim.
static int run_one_batch(eio_pool *p, int caller_is_waiter) {
    eio_job *j = p->head;
    if (j == NULL) return 0;
    int is_urgent = j->urgent;
    if (!is_urgent && !caller_is_waiter) {
        if (p->ra_active >= p->ra_max_threads ||
            __atomic_load_n(&p->urgent_pending, __ATOMIC_ACQUIRE) > 0) {
            return 0;
        }
    }
    int64_t lo, hi;
    if (j->retry_head != NULL) {
        eio_range *r = j->retry_head;
        j->retry_head = r->next;
        lo = r->lo;
        hi = r->hi;
        free(r);
    } else {
        lo = j->next;
        hi = lo + j->batch;
        if (hi > j->n) hi = j->n;
        j->next = hi;
    }
    if (j->next >= j->n && j->retry_head == NULL) {  // fully claimed: unlink
        p->head = j->link;
        if (p->head == NULL) p->tail = NULL;
        j->link = NULL;
        j->in_queue = 0;
    }
    int track_ra = (!is_urgent && !caller_is_waiter);
    if (track_ra) {
        p->ra_active++;
        if (p->ra_active > p->ra_peak_active) p->ra_peak_active = p->ra_active;
    }
    int skip = __atomic_load_n(&j->cancel, __ATOMIC_ACQUIRE) || j->error;
    pthread_mutex_unlock(&p->mu);
    int err = 0, missed = 0;
    int64_t completed = hi - lo;
    eio_range *preempted = NULL;
    if (!skip) {
        for (int64_t i = lo; i < hi; i++) {
            if (__atomic_load_n(&j->cancel, __ATOMIC_ACQUIRE)) break;
            if (track_ra &&
                __atomic_load_n(&p->urgent_pending, __ATOMIC_ACQUIRE) > 0) {
                preempted = (eio_range *)malloc(sizeof(eio_range));
                if (preempted != NULL) {
                    preempted->lo = i;
                    preempted->hi = hi;
                    preempted->next = NULL;
                    completed = i - lo;
                    break;
                }
            }
            err = read_row(j, i, &missed);
            if (err) break;
        }
    }
    pthread_mutex_lock(&p->mu);
    if (track_ra) p->ra_active--;
    if (err && !j->error) j->error = err;
    j->misses += missed;
    if (preempted != NULL) {
        if (__atomic_load_n(&j->cancel, __ATOMIC_ACQUIRE) || j->error) {
            free(preempted);
            j->done += hi - lo;
        } else {
            j->done += completed;
            preempted->next = j->retry_head;
            j->retry_head = preempted;
            enqueue_job(p, j);
            __atomic_fetch_add(&p->ra_preemptions, 1, __ATOMIC_RELAXED);
        }
    } else {
        j->done += hi - lo;
    }
    finish_urgent_if_done(p, j);
    if (j->done >= j->n) pthread_cond_broadcast(&p->done_cv);
    if (track_ra && worker_can_run(p)) {
        pthread_cond_signal(&p->work_cv);
    }
    return 1;
}

static void *worker_main(void *arg) {
    eio_pool *p = (eio_pool *)arg;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && !worker_can_run(p)) pthread_cond_wait(&p->work_cv, &p->mu);
        if (p->stop) break;
        run_one_batch(p, 0);
    }
    pthread_mutex_unlock(&p->mu);
    free(tl_buf);
    tl_buf = NULL;
    free(tl_row_buf);
    tl_row_buf = NULL;
    return NULL;
}

static int parse_env_ra_max_threads(int nthreads) {
    int cap = EIO_DEFAULT_RA_MAX_THREADS;
    const char *raw = getenv("VLLM_DSV41_ENGRAM_FASTIO_RA_MAX_THREADS");
    if (raw != NULL && raw[0] != '\0') {
        char *end = NULL;
        long v = strtol(raw, &end, 10);
        if (end != raw && v > 0 && v <= INT_MAX) {
            cap = (int)v;
        }
    }
    if (cap < 1) cap = 1;
    if (cap > nthreads) cap = nthreads;
    return cap;
}

int eio_abi_version(void) { return EIO_ABI_VERSION; }

void *eio_pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    eio_pool *p = (eio_pool *)calloc(1, sizeof(eio_pool));
    if (p == NULL) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->work_cv, NULL);
    pthread_cond_init(&p->done_cv, NULL);
    p->ra_max_threads = parse_env_ra_max_threads(nthreads);
    p->threads = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    if (p->threads == NULL) { free(p); return NULL; }
    for (int i = 0; i < nthreads; i++) {
        if (pthread_create(&p->threads[i], NULL, worker_main, p) != 0) break;
        p->nthreads++;
    }
    if (p->ra_max_threads > p->nthreads && p->nthreads > 0) {
        p->ra_max_threads = p->nthreads;
    }
    return p;
}

int eio_pool_threads(void *pool) { return ((eio_pool *)pool)->nthreads; }

int eio_pool_get_ra_max_threads(void *pool) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return 0;
    pthread_mutex_lock(&p->mu);
    int v = p->ra_max_threads;
    pthread_mutex_unlock(&p->mu);
    return v;
}

void eio_pool_set_ra_max_threads(void *pool, int max_threads) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return;
    pthread_mutex_lock(&p->mu);
    if (max_threads < 1) max_threads = 1;
    if (p->nthreads > 0 && max_threads > p->nthreads) max_threads = p->nthreads;
    p->ra_max_threads = max_threads;
    if (worker_can_run(p)) pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->mu);
}

int eio_pool_ra_peak_active(void *pool) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return 0;
    pthread_mutex_lock(&p->mu);
    int v = p->ra_peak_active;
    pthread_mutex_unlock(&p->mu);
    return v;
}

int64_t eio_pool_ra_preemptions(void *pool) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return 0;
    return __atomic_load_n(&p->ra_preemptions, __ATOMIC_RELAXED);
}

int eio_pool_urgent_pending(void *pool) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL) return 0;
    return __atomic_load_n(&p->urgent_pending, __ATOMIC_ACQUIRE);
}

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

static void *submit_job(eio_pool *p, eio_cache *cache, int fd, int dfd, int mode,
                        const int64_t *row_ids, const int64_t *offsets,
                        const int64_t *dst_indices, int64_t n, int64_t row_bytes,
                        uint8_t *dst, int64_t dst_stride, int64_t batch,
                        int urgent, int wake_all, int miss_only) {
    if (p == NULL || n < 0 || row_bytes <= 0 || row_bytes > EIO_MAX_ROW) return NULL;
    if (dst != NULL && dst_stride < row_bytes) return NULL;
    if (dst == NULL && (cache == NULL || row_ids == NULL)) return NULL;
    if (cache != NULL && (row_ids == NULL || cache->row_bytes != row_bytes)) return NULL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID &&
        mode != EIO_BUFFERED_PROBE) return NULL;
    if ((mode == EIO_DIRECT || mode == EIO_HYBRID) && dfd < 0) return NULL;

    eio_job *j = (eio_job *)calloc(1, sizeof(eio_job));
    if (j == NULL) return NULL;
    size_t alloc_n = (size_t)(n > 0 ? n : 1);
    j->offsets = (int64_t *)malloc(alloc_n * sizeof(int64_t));
    if (j->offsets == NULL) { free(j); return NULL; }
    if (n > 0) memcpy(j->offsets, offsets, (size_t)n * sizeof(int64_t));
    if (cache != NULL) {
        j->row_ids = (int64_t *)malloc(alloc_n * sizeof(int64_t));
        if (j->row_ids == NULL) { free(j->offsets); free(j); return NULL; }
        if (n > 0) memcpy(j->row_ids, row_ids, (size_t)n * sizeof(int64_t));
    }
    if (dst_indices != NULL) {
        j->dst_indices = (int64_t *)malloc(alloc_n * sizeof(int64_t));
        if (j->dst_indices == NULL) {
            free(j->row_ids);
            free(j->offsets);
            free(j);
            return NULL;
        }
        if (n > 0) memcpy(j->dst_indices, dst_indices, (size_t)n * sizeof(int64_t));
    }

    j->fd = fd; j->dfd = dfd; j->mode = mode; j->cache = cache; j->miss_only = miss_only ? 1 : 0;
    j->n = n; j->row_bytes = row_bytes;
    j->dst = dst; j->dst_stride = dst_stride;
    j->batch = batch > 0 ? batch : 16;
    j->urgent = urgent ? 1 : 0;
    if (n == 0) return j;

    pthread_mutex_lock(&p->mu);
    if (j->urgent) {
        j->urgent_counted = 1;
        __atomic_fetch_add(&p->urgent_pending, 1, __ATOMIC_RELEASE);
    }
    enqueue_job(p, j);
    int64_t batches = (n + j->batch - 1) / j->batch;
    if (j->urgent) {
        if (wake_all || batches >= p->nthreads) {
            pthread_cond_broadcast(&p->work_cv);
        } else {
            for (int64_t i = 0; i < batches; i++) pthread_cond_signal(&p->work_cv);
        }
    } else if (__atomic_load_n(&p->urgent_pending, __ATOMIC_ACQUIRE) == 0 &&
               p->ra_active < p->ra_max_threads) {
        int avail = p->ra_max_threads - p->ra_active;
        int64_t to_wake = batches < (int64_t)avail ? batches : (int64_t)avail;
        if (to_wake >= p->nthreads) {
            pthread_cond_broadcast(&p->work_cv);
        } else {
            for (int64_t i = 0; i < to_wake; i++) pthread_cond_signal(&p->work_cv);
        }
    }
    pthread_mutex_unlock(&p->mu);
    return j;
}

void *eio_submit_cached(void *pool, void *cache, int fd, int dfd, int mode,
                        const int64_t *row_ids, const int64_t *offsets, int64_t n,
                        int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
                        int urgent) {
    if (mode == EIO_BUFFERED_PROBE) return NULL;   // internal mode
    return submit_job((eio_pool *)pool, (eio_cache *)cache, fd, dfd, mode, row_ids, offsets,
                      NULL, n, row_bytes, dst, dst_stride, batch, urgent, 1, 0);
}

void *eio_submit(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
                 int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
                 int urgent) {
    return eio_submit_cached(pool, NULL, fd, dfd, mode, NULL, offsets, n, row_bytes, dst,
                             dst_stride, batch, urgent);
}

static int wait_job(eio_pool *p, eio_job *j, int cancel, int64_t *misses, int help_urgent) {
    if (j == NULL) return EINVAL;
    pthread_mutex_lock(&p->mu);
    if (cancel) {
        __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
        if (j->next < j->n) {
            j->done += j->n - j->next;
            j->next = j->n;
        }
        while (j->retry_head != NULL) {
            eio_range *r = j->retry_head;
            j->retry_head = r->next;
            j->done += r->hi - r->lo;
            free(r);
        }
        unlink_job(p, j);
        finish_urgent_if_done(p, j);
    }
    while (j->done < j->n) {
        if (p->head == j || (help_urgent && p->head != NULL && p->head->urgent)) {
            run_one_batch(p, 1);
        } else {
            pthread_cond_wait(&p->done_cv, &p->mu);
        }
    }
    int err = j->error;
    if (misses) *misses = j->misses;
    pthread_mutex_unlock(&p->mu);
    while (j->retry_head != NULL) {
        eio_range *r = j->retry_head;
        j->retry_head = r->next;
        free(r);
    }
    free(j->dst_indices);
    free(j->row_ids);
    free(j->offsets);
    free(j);
    return err;
}

int eio_wait(void *pool, void *job, int cancel, int64_t *misses) {
    return wait_job((eio_pool *)pool, (eio_job *)job, cancel, misses, 0);
}

int eio_cache_preload(void *pool, void *cache, int fd, int dfd, int mode,
                      const int64_t *row_ids, const int64_t *offsets, int64_t n,
                      int64_t batch) {
    eio_cache *c = (eio_cache *)cache;
    if (pool == NULL || c == NULL || n < 0) return EINVAL;
    if (n == 0) return 0;
    if (row_ids == NULL || offsets == NULL) return EINVAL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID) return EINVAL;
    if ((mode == EIO_DIRECT || mode == EIO_HYBRID) && dfd < 0) return EINVAL;
    void *j = submit_job((eio_pool *)pool, c, fd, dfd, mode, row_ids, offsets, NULL,
                         n, c->row_bytes, NULL, c->row_bytes, batch > 0 ? batch : 16, 0, 1, 0);
    if (j == NULL) return EINVAL;
    return wait_job((eio_pool *)pool, (eio_job *)j, 0, NULL, 0);
}

int eio_read_cached(void *pool, void *cache, int fd, int dfd, int mode,
                    const int64_t *row_ids, const int64_t *offsets, int64_t n,
                    int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
                    int64_t probe_max, int64_t par_min, int64_t *misses) {
    if (misses) *misses = 0;
    if (n <= 0) return 0;
    if (row_bytes <= 0 || row_bytes > EIO_MAX_ROW || dst_stride < row_bytes) return EINVAL;

    eio_cache *c = (eio_cache *)cache;
    if (c != NULL) {
        if (row_ids == NULL || c->row_bytes != row_bytes) return EINVAL;
        if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID) return EINVAL;
        if ((mode == EIO_DIRECT || mode == EIO_HYBRID) && dfd < 0) return EINVAL;
        if (n <= EIO_CACHE_INLINE_MAX) {
            int64_t stack_buf[EIO_CACHE_INLINE_MAX * 3];
            int64_t *miss_idx = stack_buf;
            int64_t *miss_ids = stack_buf + n;
            int64_t *miss_off = stack_buf + 2 * n;
            int64_t m = 0;
            for (int64_t i = 0; i < n; i++) {
                if (!cache_lookup(c, row_ids[i], dst + i * dst_stride)) {
                    miss_idx[m] = i;
                    miss_ids[m] = row_ids[i];
                    miss_off[m] = offsets[i];
                    m++;
                }
            }
            int err = 0;
            if (m > 0) {
                int64_t mb = (m <= 64) ? 1 : (batch < 4 ? batch : 4);
                void *j = submit_job((eio_pool *)pool, c, fd, dfd, mode, miss_ids, miss_off,
                                     miss_idx, m, row_bytes, dst, dst_stride, mb, 1, 0, 1);
                err = j ? wait_job((eio_pool *)pool, (eio_job *)j, 0, NULL, 1) : EINVAL;
            }
            if (misses) *misses = m;
            return err;
        }
        // Large read (prefill): probe and fill in parallel across the thread pool.
        void *j = submit_job((eio_pool *)pool, c, fd, dfd, mode, row_ids, offsets, NULL,
                             n, row_bytes, dst, dst_stride, batch, 1, 1, 0);
        if (j == NULL) return EINVAL;
        return wait_job((eio_pool *)pool, (eio_job *)j, 0, misses, 0);
    }

    if (par_min > 0 && n >= par_min && n <= probe_max && mode != EIO_DIRECT) {
        int job_mode = mode == EIO_BUFFERED ? EIO_BUFFERED_PROBE : mode;
        void *j = submit_job((eio_pool *)pool, NULL, fd, dfd, job_mode, NULL, offsets, NULL,
                             n, row_bytes, dst, dst_stride, batch, 1, 0, 0);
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

int eio_read(void *pool, int fd, int dfd, int mode, const int64_t *offsets, int64_t n,
             int64_t row_bytes, uint8_t *dst, int64_t dst_stride, int64_t batch,
             int64_t probe_max, int64_t par_min, int64_t *misses) {
    return eio_read_cached(pool, NULL, fd, dfd, mode, NULL, offsets, n, row_bytes, dst,
                           dst_stride, batch, probe_max, par_min, misses);
}

// dst[dst_idx[k]] = src[src_idx[k]] for k < n (row copies between two host tables).
void eio_gather(uint8_t *dst, int64_t dst_stride, const int64_t *dst_idx, const uint8_t *src,
                int64_t src_stride, const int64_t *src_idx, int64_t n, int64_t row_bytes) {
    for (int64_t k = 0; k < n; k++) {
        memcpy(dst + dst_idx[k] * dst_stride, src + src_idx[k] * src_stride, (size_t)row_bytes);
    }
}

// ---- decode-path staging (ABI 2 + ABI 3 cache) --------------------------------------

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
    void *cache;             // ABI 3: optional eio_cache* (NULL = no RAM row cache)
    // out
    int64_t num_unique;
    int64_t misses;          // weight rows that missed cache (or page cache if cache==NULL)
} eio_table;

int eio_table_size(void) { return (int)sizeof(eio_table); }

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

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
    if (m > 1 && m <= 32) {
        for (int64_t i = 1; i < m; i++) {
            int64_t key = keys[i];
            int64_t j = i - 1;
            while (j >= 0 && keys[j] > key) {
                keys[j + 1] = keys[j];
                j--;
            }
            keys[j + 1] = key;
        }
    } else if (m > 32) {
        qsort(keys, (size_t)m, sizeof(int64_t), cmp_i64);
    }
    int64_t u = 0;
    for (int64_t k = 0; k < m; k++) {
        int64_t id = keys[k] >> 32;
        if (u == 0 || t->unique[u - 1] != id) t->unique[u++] = id;
        t->row_map[keys[k] & 0xffffffffLL] = (int32_t)(u - 1);
    }
    return u;
}

int eio_stage_tables(void *pool, eio_table *tables, int ntables, int64_t tokens, int64_t heads,
                     int64_t valid_heads, int mode, int64_t batch, int64_t par_min) {
    eio_pool *p = (eio_pool *)pool;
    if (p == NULL || tables == NULL || ntables < 1 || ntables > 8) return EINVAL;
    if (tokens < 0 || heads < 1 || heads > 4096 || tokens > (1 << 20)) return EINVAL;
    if (mode != EIO_BUFFERED && mode != EIO_DIRECT && mode != EIO_HYBRID) return EINVAL;
    int64_t slots = tokens * heads;
    for (int i = 0; i < ntables; i++) { tables[i].num_unique = 0; tables[i].misses = 0; }
    if (slots == 0) return 0;
    // Scratch: keys[slots], offsets[slots], miss_idx[slots], miss_ids[slots]
    int64_t stack_scratch[EIO_CACHE_INLINE_MAX * 4];
    int64_t *heap_scratch = NULL;
    int64_t *scratch = stack_scratch;
    if (slots > EIO_CACHE_INLINE_MAX) {
        heap_scratch = (int64_t *)malloc((size_t)slots * 4 * sizeof(int64_t));
        if (heap_scratch == NULL) return ENOMEM;
        scratch = heap_scratch;
    }
    int64_t *keys = scratch;
    int64_t *offsets = scratch + slots;
    int64_t *miss_idx = scratch + 2 * slots;
    int64_t *miss_ids = scratch + 3 * slots;
    void *jobs[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    int job_miss_preset[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int err = 0;
    for (int i = 0; i < ntables && !err; i++) {
        eio_table *t = &tables[i];
        if (t->w_bytes <= 0 || t->w_bytes > EIO_MAX_ROW || t->dst_w_stride < t->w_bytes ||
            t->scale == NULL || t->scale_bytes <= 0 || t->dst_s_stride < t->scale_bytes ||
            t->row0 < 0 || t->row_end > 0x7fffffffLL) {
            err = EINVAL;
            break;
        }
        eio_cache *c = (eio_cache *)t->cache;
        if (c != NULL) {
            if (c->row_bytes != t->w_bytes ||
                ((mode == EIO_DIRECT || mode == EIO_HYBRID) && t->dfd < 0)) {
                err = EINVAL;
                break;
            }
        }
        int64_t u = unique_plan(t, tokens, heads, valid_heads, keys);
        t->num_unique = u;
        for (int64_t k = 0; k < u; k++) {
            memcpy(t->dst_s + k * t->dst_s_stride,
                   t->scale + (t->unique[k] - t->row0) * t->scale_bytes, (size_t)t->scale_bytes);
        }
        if (u == 0) continue;
        if (c != NULL) {
            if (u <= EIO_CACHE_INLINE_MAX) {
                int64_t m = 0;
                for (int64_t k = 0; k < u; k++) {
                    int64_t rid = t->unique[k];
                    if (!cache_lookup(c, rid, t->dst_w + k * t->dst_w_stride)) {
                        miss_idx[m] = k;
                        miss_ids[m] = rid;
                        offsets[m] = t->w_base + rid * t->w_bytes;
                        m++;
                    }
                }
                t->misses = m;
                if (m > 0) {
                    int64_t mb = (m <= 64) ? 1 : (batch < 4 ? batch : 4);
                    jobs[i] = submit_job(p, c, t->fd, t->dfd, mode, miss_ids, offsets, miss_idx,
                                         m, t->w_bytes, t->dst_w, t->dst_w_stride, mb, 1, 0, 1);
                    job_miss_preset[i] = 1;
                    if (jobs[i] == NULL) err = EINVAL;
                }
            } else {
                for (int64_t k = 0; k < u; k++) {
                    offsets[k] = t->w_base + t->unique[k] * t->w_bytes;
                }
                jobs[i] = submit_job(p, c, t->fd, t->dfd, mode, t->unique, offsets, NULL,
                                     u, t->w_bytes, t->dst_w, t->dst_w_stride, batch, 1, 0, 0);
                if (jobs[i] == NULL) err = EINVAL;
            }
            continue;
        }
        for (int64_t k = 0; k < u; k++) {
            offsets[k] = t->w_base + t->unique[k] * t->w_bytes;
        }
        if (mode == EIO_DIRECT || (par_min > 0 && u >= par_min)) {
            int job_mode = mode == EIO_BUFFERED ? EIO_BUFFERED_PROBE : mode;
            jobs[i] = submit_job(p, NULL, t->fd, t->dfd, job_mode, NULL, offsets, NULL,
                                 u, t->w_bytes, t->dst_w, t->dst_w_stride, batch, 1, 0, 0);
            if (jobs[i] == NULL) err = EINVAL;
        } else {
            err = eio_read(pool, t->fd, t->dfd, mode, offsets, u, t->w_bytes, t->dst_w,
                           t->dst_w_stride, batch, u, 0, &t->misses);
        }
    }
    for (int i = 0; i < ntables; i++) {      // every submitted job is waited for, also on error
        if (jobs[i] == NULL) continue;
        int e = wait_job(p, (eio_job *)jobs[i], 0,
                         job_miss_preset[i] ? NULL : &tables[i].misses, 1);
        if (e && !err) err = e;
    }
    free(heap_scratch);
    return err;
}
