/*
 * cacheprobe.c  --  L2 eviction-set finder + eviction-labeling engine
 * ------------------------------------------------------------------------
 * Part of the "Learning and Identifying Cache Replacement Policies" project.
 * This is the HARDWARE-measurement counterpart of the NumPy simulator in
 * src/cpl/policies/fast.py: instead of computing the victim from a known
 * policy, it OBSERVES the victim on a real CPU so the GRU can be trained on
 * (access history -> evicted way) samples measured from the machine itself.
 *
 * Scope / assumptions (match report section "Reverse-Engineering Setting"):
 *   - Runs with ordinary user privileges on a machine we own.
 *   - Targets one physical cache SET of a W-way cache (default: the core-
 *     private L2). It never touches another process's memory; every address
 *     comes from one buffer we allocate ourselves.
 *   - Noise-tolerant by repetition: each history is measured R times and the
 *     per-trial victims are aggregated into victim_counts (spec section 4.1,
 *     8.1), exactly the field the trainer consumes.
 *
 * Method (standard, e.g. Vila et al., "Theory and Practice of Finding
 * Eviction Sets", S&P 2019):
 *   1. Allocate a large buffer and treat one address-per-page offset as a
 *      candidate. Candidates sharing a page offset share the low set-index
 *      bits; the finder discovers which ones also collide in the higher bits
 *      purely by timing, so no knowledge of the physical mapping is needed.
 *   2. Reduce a big candidate set to a minimal set that evicts a target
 *      (group-elimination). Those addresses are mutually congruent: they all
 *      map to the same cache set and are our "blocks" b0..b(W-1).
 *   3. For each history: fill the set with b0..b(W-1), replay the accesses,
 *      access one more congruent "new" block to force an eviction, then probe
 *      b0..b(W-1) and report the way that became slow (the victim).
 *
 * Build:
 *   Linux   : gcc -O2 -march=native -o cacheprobe     cacheprobe.c
 *   Windows : gcc -O2 -march=native -o cacheprobe.exe cacheprobe.c   (MSYS2 gcc)
 * The Python driver (cpl.data.hw_measure) builds it automatically if missing.
 * On Linux, run the driver under sudo for SCHED_FIFO + huge pages (best timing).
 *
 * Protocol (kept dead simple so the Python side owns all the bookkeeping):
 *   argv: --core C --ways W --pool P --repeats R --buf-mb MB
 *         --in hist.txt --out res.txt [--threshold T] [--l1-fill N] [--verbose]
 *         stream mode: --stream [--tiers [--l1-thr T1]] [--dump-times times.txt]
 *           --tiers labels every access L1 / L2 / DRAM from its latency, with both
 *           cut-offs calibrated per run; res.txt then holds "nL1,nHit" per access.
 *           A stream entry of -1 ("D", crafted tests only; needs --l1-fill or
 *           --tiers) drains L1 through the L1-flush set without touching the L2
 *           set; it is not timed and is written as "D".
 *           Stream mode runs each stream as generated code that touches no memory
 *           in the measured sets, resets both sets to empty before every repeat,
 *           calibrates with the same code, and refuses to measure unless a
 *           capacity self-test passes (see "stream mode with generated code").
 *           --l1-ways N (default: sysfs) for the self-test; --no-jit = old C loop.
 *           With generated code, -2 ("F", calibration/crafted only) flushes the
 *           line accessed just before it, untimed, written as "F".
 *   hist.txt : line 1 "N" (#histories); then N lines "L i0 i1 ... i(L-1)"
 *              where each ik is a block index in [0, P). Indices >= W are
 *              congruent "miss" blocks (used by RRIP-style histories).
 *   res.txt  : N lines, each R integers = victim way per trial (-1 = no
 *              eviction detected that trial).
 *   Calibration / eviction-set stats are printed to stderr.
 */

#ifdef _WIN32
#include <windows.h>
#else
#define _GNU_SOURCE
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <x86intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----- tunables (overridable via argv) ----------------------------------- */
static size_t PAGE       = 4096;   /* candidates one-per-page => shared offset */
static int    ACCESS_REPS = 4;     /* traversals per congruence test           */
static int    CAL_SAMPLES = 2048;  /* samples per calibration bucket           */
static int    VOTES       = 5;     /* majority-vote repeats per eviction test  */
static int    REDUCE_TRIES = 12;   /* reshuffle+retry attempts to reach W      */

/* ----- timing primitives ------------------------------------------------- */
static inline void mem_load(volatile char *p) { (void)*p; }

static inline uint64_t time_load(volatile char *p) {
    unsigned aux;
    _mm_mfence(); _mm_lfence();
    uint64_t t0 = __rdtscp(&aux); _mm_lfence();
    (void)*p;
    _mm_lfence();
    uint64_t t1 = __rdtscp(&aux); _mm_lfence();
    return t1 - t0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static uint64_t pct_u64(uint64_t *v, int n, double p) { /* v must be sorted */
    int i = (int)(p * (n - 1) + 0.5);
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return v[i];
}

/* ----- globals ----------------------------------------------------------- */
static char   *g_buf   = NULL;
static size_t  g_bufsz = 0;
static uint64_t g_thr  = 0;   /* slow/fast threshold in cycles */
static int      g_verbose = 0;
static double   g_min_detect = 0.60;  /* required victim-detection rate         */
static int      g_force = 0;          /* accept best-effort pool below threshold */
static int      g_sim = 0;            /* self-test: software tree-PLRU, no measure*/
static int      g_miss = 0;           /* miss mode: report the trigger's evicted BLOCK id */
static int      g_stream = 0;         /* stream mode: per-access hit/miss vector  */
static int      g_flush = 1;          /* flush the set at each trial start        */
static int      g_l1_want = 0;        /* desired size of the L1-flush set          */
static int      g_tiers = 0;          /* stream mode: label each access L1 / L2 / DRAM */
static uint64_t g_thr_l1 = 0;         /* L1/L2 cut-off in cycles (time <= it => L1)    */
static FILE    *g_dump = NULL;        /* --dump-times: raw per-access timings          */

/* L1-flush set: addresses at the TARGET's page offset (so they land in the same
 * L1 set as every block) but NOT congruent in L2 (different L2 set). Accessing
 * them between the trigger and the probe evicts the blocks from the small L1
 * without disturbing their L2 state, so the probe reads true L2 residency.
 * Built in find_congruent_pool. Used only if --l1-fill > 0. */
static char   **g_l1fill   = NULL;
static int      g_l1fill_n = 0;

/* Reset set (stream mode): 2W lines congruent with the pool in L2 (so also in L1)
 * but not in the pool. Loading them evicts every foreign line from the target L1
 * and L2 sets; flushing them then leaves both sets empty. Built in find_congruent_pool. */
static char   **g_l2fill   = NULL;
static int      g_l2fill_n = 0;
static int      g_jit = 1;            /* stream mode via generated code (--no-jit: old C loop) */
static int      g_l1_ways = 0;        /* for the self-test; 0 = read sysfs, else skip L1 check */
static int      g_huge = 0;           /* buffer is on 2 MiB pages (address bits 0..20 = physical) */
static int      g_l2_sets = 1024;     /* --l2-sets: L2 set count, for conditioning traffic       */
/* --precond-cycle: measure every stream once per listed condition (one output line each):
 * 0 none, 1 thrash (4 passes over 1.5x the L2 size), 2 fit (4 passes over half the L2 size),
 * 3 reuse (one pass over 4x the L2 size, each line re-read after 4 newer lines of its set),
 * 100+N "miss:N" (exactly N extra L2 misses in other sets: one line per page, pages in a
 * scrambled order so no prefetcher can follow, each line flushed afterwards so it misses
 * again in the next repeat) -- the counter test. */
static int      g_pc[64], g_pc_n = 0;  /* kinds 0-3, or 100+N for "miss:N" (N extra L2 misses) */
static int      g_set = -1;           /* --set S: measure L2 set S (pool built by address arithmetic) */
static int      g_pc_margin = 0;      /* --precond-margin: ALSO skip lines within this many L2 set
                                         indices of the target (experiments only; the page rule below
                                         is what keeps prefetched neighbours out of the target set) */
static int      g_reset = 1;          /* per-repeat reset, --reset: 0 "flush" = flush the pool lines
                                         only (as the old loop); 1 "l1" (default) = also fill the
                                         L1 set with the L1-drain lines and flush them, so L1 starts
                                         empty while the L2 set is left alone; 2 "fill" = fill BOTH
                                         sets with the reset set and flush it. "fill" made L2 labels
                                         vary between repeats on the Celeron (2026-11-27).
                                         3 "sync" = "l1" plus a replacement-state reset of the L2
                                         set, see jit_build (2026-11-28).                           */
static int      g_sync_w = 0;         /* --reset sync: L2 ways (W), set in main                    */

/* ----- affinity / priority ----------------------------------------------- */
static void pin_and_boost(int core) {
#ifdef _WIN32
    DWORD_PTR mask = (DWORD_PTR)1 << core;
    if (!SetThreadAffinityMask(GetCurrentThread(), mask))
        fprintf(stderr, "[warn] SetThreadAffinityMask(core=%d) failed\n", core);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    Sleep(1); /* let the scheduler settle on the pinned core */
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        fprintf(stderr, "[warn] sched_setaffinity(core=%d) failed\n", core);
    struct sched_param sp;
    sp.sched_priority = sched_get_priority_max(SCHED_FIFO);
    if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
        setpriority(PRIO_PROCESS, 0, -20);      /* best effort without root */
        fprintf(stderr, "[warn] SCHED_FIFO denied (run with sudo for the most "
                        "stable timing); falling back to nice -20\n");
    }
    usleep(1000); /* let the scheduler settle on the pinned core */
#endif
}

/* ----- buffer ------------------------------------------------------------ */
#ifdef _WIN32
/* Enable SeLockMemoryPrivilege so VirtualAlloc(MEM_LARGE_PAGES) can be used.
 * Needs the account to hold "Lock pages in memory" (Local Security Policy) and
 * the process to run elevated; returns 0 otherwise (caller falls back). */
static int enable_lock_memory_privilege(void) {
    HANDLE tok;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok))
        return 0;
    TOKEN_PRIVILEGES tp;
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    int ok = LookupPrivilegeValue(NULL, SE_LOCK_MEMORY_NAME, &tp.Privileges[0].Luid)
          && AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), NULL, NULL)
          && GetLastError() == ERROR_SUCCESS;   /* not ERROR_NOT_ALL_ASSIGNED */
    CloseHandle(tok);
    return ok;
}
#endif

static int alloc_buffer(size_t bytes) {
#ifdef _WIN32
    /* Prefer 2 MiB large pages: contiguous physical memory lets candidates at the
     * same page offset also share the higher L2 set-index bits, so the eviction-set
     * finder works (impossible with scattered 4 KiB pages on a many-set L2). */
    SIZE_T lp = GetLargePageMinimum();
    if (lp && enable_lock_memory_privilege()) {
        size_t rounded = ((bytes + lp - 1) / lp) * lp;
        void *p = VirtualAlloc(NULL, rounded, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p) {
            g_buf = (char *)p; g_bufsz = rounded;
            fprintf(stderr, "[mem] Windows large pages (%zu MiB page, %zu MiB buffer)\n",
                    (size_t)lp >> 20, g_bufsz >> 20);
        } else {
            fprintf(stderr, "[mem] large-page alloc failed (err %lu; RAM may be fragmented, reboot/retry)\n",
                    (unsigned long)GetLastError());
        }
    }
    if (!g_buf) {
        g_buf = (char *)VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!g_buf) { fprintf(stderr, "[err] VirtualAlloc(%zu) failed\n", bytes); return 0; }
        g_bufsz = bytes;
        fprintf(stderr, "[mem] 4 KiB pages (no large pages: grant 'Lock pages in memory' + run as "
                        "Administrator for a reliable L2 finder)\n");
    }
#else
    /* Prefer 2 MiB huge pages: contiguous physical memory means candidates at
     * the same page offset also share the higher set-index bits, so a full
     * eviction set is much easier to find. Fall back to 4 KiB pages. */
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p == MAP_FAILED) {
        p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "[err] mmap(%zu) failed\n", bytes); return 0; }
        fprintf(stderr, "[mem] 4 KiB pages (no huge pages; "
                        "`sudo sysctl vm.nr_hugepages=256` makes the finder more reliable)\n");
    } else {
        fprintf(stderr, "[mem] 2 MiB huge pages\n");
        g_huge = 1;
    }
    g_buf = (char *)p;
    g_bufsz = bytes;
#endif
    for (size_t i = 0; i < g_bufsz; i += PAGE) g_buf[i] = (char)i; /* fault in */
    return 1;
}

/* Candidate address for page index i at a fixed within-page offset. */
static char *candidate(size_t i, size_t offset) { return g_buf + i * PAGE + offset; }

/* ----- congruence tests -------------------------------------------------- */
/* One prime/probe: bring `target` in, traverse `set` (forward then backward to
 * blunt the stride prefetcher), then time `target`. Slow => the set evicted it. */
static int evicts_once(char **set, int n, char *target) {
    mem_load(target);
    _mm_mfence();
    for (int r = 0; r < ACCESS_REPS; r++) {
        if (r & 1) for (int i = n - 1; i >= 0; i--) mem_load(set[i]);
        else       for (int i = 0; i < n; i++)      mem_load(set[i]);
    }
    _mm_mfence();
    return time_load(target) > g_thr;
}

/* Majority vote over VOTES primes: robust on a noisy machine. */
static int evicts(char **set, int n, char *target) {
    int hits = 0;
    for (int v = 0; v < VOTES; v++) hits += evicts_once(set, n, target);
    return 2 * hits > VOTES;
}

/* ----- calibration ------------------------------------------------------- */
/* Measure resident-hit vs flushed-miss latency and place the threshold just
 * above the hit distribution so an L2->L3 eviction still reads as "slow". */
static void calibrate(char **pool, int pool_n) {
    uint64_t *hit  = malloc(sizeof(uint64_t) * CAL_SAMPLES);
    uint64_t *miss = malloc(sizeof(uint64_t) * CAL_SAMPLES);
    char *p = pool_n ? pool[0] : g_buf;

    for (int i = 0; i < CAL_SAMPLES; i++) { mem_load(p); hit[i] = time_load(p); }
    for (int i = 0; i < CAL_SAMPLES; i++) {
        _mm_clflush(p); _mm_mfence();
        miss[i] = time_load(p);
    }
    qsort(hit,  CAL_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(miss, CAL_SAMPLES, sizeof(uint64_t), cmp_u64);
    uint64_t hit_p50  = pct_u64(hit,  CAL_SAMPLES, 0.50);
    uint64_t hit_p90  = pct_u64(hit,  CAL_SAMPLES, 0.90);
    uint64_t miss_p10 = pct_u64(miss, CAL_SAMPLES, 0.10);
    uint64_t miss_p50 = pct_u64(miss, CAL_SAMPLES, 0.50);

    if (g_thr == 0) { /* auto unless --threshold given */
        uint64_t mid = (hit_p90 + miss_p10) / 2;
        uint64_t floor = hit_p50 + 25;          /* catch L2->L3 (~+30-50cyc) */
        g_thr = mid > floor ? mid : floor;
    }
    fprintf(stderr,
        "[calib] hit p50=%llu p90=%llu | miss p10=%llu p50=%llu | threshold=%llu\n",
        (unsigned long long)hit_p50, (unsigned long long)hit_p90,
        (unsigned long long)miss_p10, (unsigned long long)miss_p50,
        (unsigned long long)g_thr);
    if (miss_p10 <= hit_p90 + 10)
        fprintf(stderr, "[warn] hit/miss distributions overlap; expect noisy "
                        "labels. Try pinning to an idle core or raising --repeats.\n");
    free(hit); free(miss);
}

/* Cut-off between two sorted latency samples `lo` (nlo samples, faster tier) and
 * `hi` (nhi samples, slower tier): the threshold T (time <= T => faster tier) with
 * the lowest misclassification RATE, lo-above-T/nlo + hi-at-or-below-T/nhi, so
 * samples of unequal size weigh equally; ties broken by the middle of the best
 * range. Only T in [lo[0], max(lo[last], hi[0])] can be optimal. Writes the number
 * of misclassified samples at the chosen cut to *err. */
static uint64_t best_cut(const uint64_t *lo, int nlo, const uint64_t *hi, int nhi, int *err) {
    uint64_t a = lo[0], b = lo[nlo - 1] > hi[0] ? lo[nlo - 1] : hi[0];
    int64_t best = -1; uint64_t first = a, last = a;
    int i = 0, j = 0, best_cnt = 0;   /* i: #lo <= T, j: #hi <= T */
    for (uint64_t T = a; T <= b; T++) {
        while (i < nlo && lo[i] <= T) i++;
        while (j < nhi && hi[j] <= T) j++;
        int64_t e = (int64_t)(nlo - i) * nhi + (int64_t)j * nlo;   /* rate, scaled by nlo*nhi */
        if (best < 0 || e < best) { best = e; first = last = T; best_cnt = (nlo - i) + j; }
        else if (e == best) last = T;
    }
    *err = best_cnt;
    return (first + last) / 2;
}

/* Three-tier calibration for --tiers: time a pool line that is
 *   L1-resident: just loaded;
 *   L2-resident: loaded, then pushed out of L1 by the L1-flush set (same L1 set,
 *                different L2 set, so the line stays in L2);
 *   in DRAM:     flushed.
 * Sets g_thr_l1 (L1|L2) and g_thr (L2|DRAM) at the cuts with the fewest
 * misclassified calibration samples, unless given on the command line. */
static void calibrate_tiers(char *p) {
    int n = CAL_SAMPLES;
    uint64_t *t[3];
    for (int k = 0; k < 3; k++) t[k] = malloc(sizeof(uint64_t) * n);
    for (int i = 0; i < n; i++) { mem_load(p); _mm_mfence(); t[0][i] = time_load(p); }
    for (int i = 0; i < n; i++) {
        mem_load(p);
        for (int j = 0; j < g_l1fill_n; j++) mem_load(g_l1fill[j]);
        _mm_mfence();
        t[1][i] = time_load(p);
    }
    for (int i = 0; i < n; i++) { _mm_clflush(p); _mm_mfence(); t[2][i] = time_load(p); }
    for (int k = 0; k < 3; k++) qsort(t[k], n, sizeof(uint64_t), cmp_u64);

    int e12, e23;
    uint64_t c12 = best_cut(t[0], n, t[1], n, &e12), c23 = best_cut(t[1], n, t[2], n, &e23);
    if (g_thr_l1 == 0) g_thr_l1 = c12;
    if (g_thr == 0)    g_thr = c23;
    const char *nm[3] = {"L1", "L2", "DRAM"};
    for (int k = 0; k < 3; k++)
        fprintf(stderr, "[calib3] %-4s p1=%llu p50=%llu p99=%llu\n", nm[k],
                (unsigned long long)pct_u64(t[k], n, 0.01), (unsigned long long)pct_u64(t[k], n, 0.50),
                (unsigned long long)pct_u64(t[k], n, 0.99));
    fprintf(stderr, "[calib3] L1|L2 cut=%llu (%d/%d misclassified)  L2|DRAM cut=%llu (%d/%d)  "
                    "using l1_thr=%llu thr=%llu  l1_fill=%d\n",
            (unsigned long long)c12, e12, 2 * n, (unsigned long long)c23, e23, 2 * n,
            (unsigned long long)g_thr_l1, (unsigned long long)g_thr, g_l1fill_n);
    if (e12 > n / 100 || e23 > n / 100)
        fprintf(stderr, "[warn] tiers overlap by more than 1%%; labels will be noisy\n");
    for (int k = 0; k < 3; k++) free(t[k]);
}

/* ----- eviction-set finder ---------------------------------------------- */
/* Group-elimination reduction (Vila et al. baseline). Reduce candidate set C
 * (in place) to a minimal subset that still evicts `target`; returns its size.
 * On a noisy round (no single group is safely removable) it stops early, so
 * the caller checks for == W and retries with fresh candidates if not. */
static int reduce_once(char **C, int n, char *target, int W) {
    while (n > W) {
        int group = n / (W + 1); if (group < 1) group = 1;
        int removed = 0;
        for (int g = 0; g <= W && g * group < n; g++) {
            int lo = g * group, hi = lo + group; if (hi > n) hi = n;
            int m = 0;
            static char *tmp[1 << 16];
            for (int i = 0; i < n; i++) if (i < lo || i >= hi) tmp[m++] = C[i];
            if (evicts(tmp, m, target)) {      /* subset still evicts: drop group */
                memcpy(C, tmp, sizeof(char *) * m);
                n = m; removed = 1; break;
            }
        }
        if (!removed) break;                   /* stuck: let caller retry */
    }
    return n;
}

static void shuffle(int *a, int n) {
    for (int i = n - 1; i > 0; i--) { int j = rand() % (i + 1); int t = a[i]; a[i] = a[j]; a[j] = t; }
}

/* forward decl: one measured fill+trigger+probe trial */
static int run_trial(char **blk, int W, int *hist, int L, char *trigger);

/* Functionally validate a candidate pool: the thing we actually need is that
 * filling W blocks and accessing the trigger evicts exactly one *detectable*
 * block most of the time. Returns the fraction of trials with a clean victim. */
static double validate_pool(char **pool, int W, char *trigger) {
    int detected = 0, N = 128;
    for (int t = 0; t < N; t++) detected += (run_trial(pool, W, NULL, 0, trigger) >= 0);
    return (double)detected / N;
}

/* Build a pool of `need` mutually-congruent addresses (blocks + trigger).
 * Finds a minimal W-way eviction set for `target`, verifies it, then extends
 * it with further addresses confirmed congruent to that set. */
static int find_congruent_pool(char **out, int need, int W, size_t offset) {
    size_t npages = g_bufsz / PAGE;
    int cand_n = (int)(npages > 4096 ? 4096 : npages);  /* candidates for finder */
    char *target = candidate(0, offset);                /* page 0 reserved       */
    int *idx = malloc(sizeof(int) * cand_n);
    char **C = malloc(sizeof(char *) * cand_n);

    /* An evicting set reduced from thousands of candidates is "mostly
     * congruent"; with a non-LRU insertion policy its minimal size can exceed
     * W, so we accept any reliably-evicting set in [W, es_cap] and then confirm
     * the pool works by measuring real evictions. */
    int es_cap = 4 * W + 8;
    int k = 0;
    double best_det = -1.0;
    static char *best_pool[1 << 10];
    int best_k = 0;
    for (int attempt = 0; attempt < REDUCE_TRIES; attempt++) {
        for (int i = 0; i < cand_n; i++) idx[i] = i + 1; /* candidate page ids   */
        shuffle(idx, cand_n);
        for (int i = 0; i < cand_n; i++) C[i] = candidate((size_t)idx[i], offset);
        if (!evicts(C, cand_n, target)) {
            fprintf(stderr, "[err] candidate set does not evict target; raise --buf-mb\n");
            free(idx); free(C); return 0;
        }
        int es_n = reduce_once(C, cand_n, target, W);
        if (es_n > es_cap || !evicts(C, es_n, target)) {
            fprintf(stderr, "[evset] attempt %d: size=%d not usable; retrying\n", attempt + 1, es_n);
            continue;
        }
        /* build pool = target + eviction set, extended with more congruent pages */
        k = 0;
        out[k++] = target;
        for (int i = 0; i < es_n && k < need; i++) out[k++] = C[i];
        for (int i = 0; i < cand_n && k < need; i++) {
            char *c = candidate((size_t)(i + 1), offset);
            int dup = 0;
            for (int j = 0; j < k; j++) if (out[j] == c) { dup = 1; break; }
            if (!dup && evicts(C, es_n, c)) out[k++] = c;
        }
        if (k < need) {
            fprintf(stderr, "[evset] attempt %d: only %d/%d congruent; retrying\n", attempt + 1, k, need);
            continue;
        }
        if (g_stream) {        /* L2-congruent lines OUTSIDE the pool: the per-repeat reset */
            int want = 2 * W;  /* fills the set with them, then flushes them (stream mode)  */
            free(g_l2fill);
            g_l2fill = malloc(sizeof(char *) * want);
            int m = 0;
            for (int i = 0; i < cand_n && m < want; i++) {
                char *c = candidate((size_t)(i + 1), offset);
                int inpool = 0;
                for (int j = 0; j < k; j++) if (out[j] == c) { inpool = 1; break; }
                if (!inpool && evicts(C, es_n, c)) g_l2fill[m++] = c;
            }
            g_l2fill_n = m;
            if (attempt == 0) fprintf(stderr, "[evset] reset set: %d L2-congruent lines\n", m);
        }
        if (g_l1_want > 0) {   /* same L1 set as the blocks, but a different L2 set */
            free(g_l1fill);
            g_l1fill = malloc(sizeof(char *) * g_l1_want);
            int m = 0;
            for (int i = 0; i < cand_n && m < g_l1_want; i++) {
                char *c = candidate((size_t)(i + 1), offset);
                int inpool = 0;
                for (int j = 0; j < k; j++) if (out[j] == c) { inpool = 1; break; }
                if (!inpool && !evicts(C, es_n, c)) g_l1fill[m++] = c;
            }
            g_l1fill_n = m;
            if (attempt == 0) fprintf(stderr, "[evset] L1-flush set: %d addresses\n", m);
        }
        double det = validate_pool(out, W, out[W]);     /* use out[W] as a trigger */
        fprintf(stderr, "[evset] attempt %d: es=%d pool=%d victim-detect=%.2f\n",
                attempt + 1, es_n, k, det);
        if (det > best_det && k <= (1 << 10)) {          /* remember best so far */
            best_det = det; best_k = k;
            for (int i = 0; i < k; i++) best_pool[i] = out[i];
        }
        if (det >= g_min_detect) {
            fprintf(stderr, "[evset] usable eviction pool found (detect=%.2f)\n", det);
            free(idx); free(C);
            return k;
        }
    }
    if (g_force && best_k >= need) {
        for (int i = 0; i < best_k; i++) out[i] = best_pool[i];
        fprintf(stderr, "[evset] --force: using best-effort pool (detect=%.2f); "
                        "expect noisy labels\n", best_det);
        free(idx); free(C);
        return best_k;
    }
    fprintf(stderr, "[err] best victim-detect=%.2f < --min-detect=%.2f after %d tries. "
                    "Check --ways matches the real associativity, pin to an idle core, "
                    "raise --buf-mb, or pass --force to proceed anyway.\n",
                    best_det, g_min_detect, REDUCE_TRIES);
    free(idx); free(C);
    return 0;
}

/* --set S: build the pool for L2 set S by address arithmetic instead of the timing
 * search. Needs huge pages: within a 2 MiB page, address bits 6..20 are physical, and
 * the L2 set is bits 6..15 (Celeron: the 24 timing-found pool lines all share them).
 * Pool and reset lines: one per 64 KiB at the set's page colour (bits 12..15) and line
 * (bits 6..11). Drain lines: the same line index, half the colours away (same L1 set,
 * another L2 set). The capacity self-test then checks every set by timing. */
static int build_pool_for_set(char **out, int need, int W, int S) {
    int colors = g_l2_sets * 64 / 4096;
    if (!g_huge || colors < 2 || S < 0 || S >= g_l2_sets) {
        fprintf(stderr, "[err] --set needs huge pages and 0 <= set < --l2-sets\n");
        return 0;
    }
    size_t line = (size_t)(S % 64) * 64, col = (size_t)(S / 64) * 4096;
    size_t col2 = (size_t)(((S / 64) + colors / 2) % colors) * 4096;
    size_t nk = g_bufsz / ((size_t)colors * 4096), k = 1;
    if ((size_t)need + 2 * (size_t)W + 2 > nk || (size_t)g_l1_want + 2 > nk) {
        fprintf(stderr, "[err] --set: buffer too small for the pool\n");
        return 0;
    }
    size_t stride = (size_t)colors * 4096;                   /* 64 KiB for 1024 sets */
    for (int i = 0; i < need; i++) out[i] = g_buf + (k++) * stride + col + line;
    free(g_l2fill); g_l2fill = malloc(sizeof(char *) * 2 * W);
    for (int i = 0; i < 2 * W; i++) g_l2fill[i] = g_buf + (k++) * stride + col + line;
    g_l2fill_n = 2 * W;
    free(g_l1fill); g_l1fill = malloc(sizeof(char *) * (size_t)g_l1_want);
    for (int i = 0; i < g_l1_want; i++) g_l1fill[i] = g_buf + (size_t)(1 + i) * stride + col2 + line;
    g_l1fill_n = g_l1_want;
    fprintf(stderr, "[set] L2 set %d: %d pool, %d reset, %d drain lines by address\n",
            S, need, g_l2fill_n, g_l1fill_n);
    return need;
}

/* ----- software tree-PLRU (self-test oracle) ----------------------------- */
/* Mirrors cpl.policies.fast.simulate_batch exactly: linear fill b0..b(W-1)
 * (block id == way index), then the history (hits), then report the way the
 * tree would evict. Used only in --sim mode to validate the whole dataset
 * pipeline without touching hardware; a --sim dataset must satisfy
 * agreement_with_label[plru] == 1.0. */
static int plru_victim(int W, const int *hist, int L) {
    int k = 0; while ((1 << k) < W) k++;      /* W = 2^k */
    int bits[64] = {0};                        /* W-1 internal nodes */
    for (int step = 0; step < W + L; step++) {
        int w = step < W ? step : hist[step - W];
        for (int d = 0; d < k; d++) {
            int node = ((1 << d) - 1) + (w >> (k - d));
            int go_right = (w >> (k - 1 - d)) & 1;
            bits[node] = 1 - go_right;
        }
    }
    int node = 0;
    for (int d = 0; d < k; d++) node = 2 * node + 1 + bits[node];
    return node - (W - 1);
}

/* ----- one measured trial ------------------------------------------------ */
/* One trial, mirroring the simulator's reset -> fill -> history -> trigger:
 *   - flush the set first (g_flush) so each trial starts from an EMPTY set and
 *     the fill deterministically loads b0..b(W-1); this is what makes repeats
 *     of the same history agree. Safe on parts with no L3 (e.g. N3450): a flush
 *     goes to DRAM and the refill is clean.
 *   - after the trigger, drain L1 (g_l1fill) so the probe reads L2, not L1.
 *   - the victim is the FIRST way over threshold: every way probed before it
 *     was a hit (resident), so returning immediately avoids the reload of the
 *     victim cascading into later ways.
 * Returns the way index, or -1 if nothing was evicted. */
static int run_trial(char **blk, int W, int *hist, int L, char *trigger) {
    if (g_sim) return plru_victim(W, hist, L);             /* self-test oracle */
    if (g_flush) {
        for (int i = 0; i < W; i++) _mm_clflush(blk[i]);
        _mm_clflush(trigger);
        _mm_mfence();
    }
    for (int i = 0; i < W; i++) mem_load(blk[i]);          /* fill the set    */
    _mm_mfence();
    for (int i = 0; i < L; i++) mem_load(blk[hist[i]]);    /* replay history  */
    _mm_mfence();
    mem_load(trigger);                                     /* force eviction  */
    _mm_mfence();
    for (int i = 0; i < g_l1fill_n; i++) mem_load(g_l1fill[i]); /* drain L1    */
    _mm_mfence();
    for (int i = 0; i < W; i++)                            /* first miss = victim */
        if (time_load(blk[i]) > g_thr) return i;
    return -1;
}

/* ----- stream mode: per-access hit/miss ---------------------------------- */
/* Replay an access stream over the congruent set and time EVERY access:
 * fast (<= threshold) = hit (resident in this core's L1/L2), slow = miss (went
 * to DRAM; the N3450 has no L3). Each repeat starts from a flushed set, so the
 * stream warms the set itself. Over R repeats we tally per-access hit counts;
 * out[t] in [0, R]. This is the black-box target: given the access sequence,
 * which accesses the real cache serves vs. misses. ``stream[t]`` indexes blk.
 * With --tiers, out_l1[t] also counts the repeats where access t was L1-fast
 * (time <= g_thr_l1), so per access: L1 = out_l1, L2 = out - out_l1, DRAM = R - out.
 * With --dump-times, every raw timing is written: one line "s r t0 t1 ..." per repeat. */
static void run_stream(char **blk, int pool, int *stream, int L, int R, int *out, int *out_l1, int s) {
    static uint64_t tm[16384];                 /* = MAX_STREAM in main */
    for (int t = 0; t < L; t++) out[t] = out_l1[t] = 0;
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < pool; c++) _mm_clflush(blk[c]);
        _mm_mfence();
        for (int t = 0; t < L; t++) {
            if (stream[t] < 0) {               /* "D" marker: drain L1, leave L2 alone */
                for (int j = 0; j < g_l1fill_n; j++) mem_load(g_l1fill[j]);
                _mm_mfence();
                tm[t] = 0;
                continue;
            }
            tm[t] = time_load(blk[stream[t]]);
            _mm_lfence();
        }
        for (int t = 0; t < L; t++) {          /* tally after the repeat: no work between loads */
            if (stream[t] < 0) continue;
            if (tm[t] <= g_thr) out[t]++;                      /* hit (L1 or L2) */
            if (g_tiers && tm[t] <= g_thr_l1) out_l1[t]++;     /* L1 hit         */
        }
        if (g_dump) {
            fprintf(g_dump, "%d %d", s, r);
            for (int t = 0; t < L; t++) fprintf(g_dump, " %llu", (unsigned long long)tm[t]);
            fputc('\n', g_dump);
        }
    }
}

/* ----- stream mode with generated code (default) ------------------------- */
/* The C loop above touches memory of its own while it measures: the stream array,
 * the pointer table, the timing array, the stack. Any of those lines that maps to
 * the measured L1 set takes one of its ways (measured on the Celeron: only 5 of 6
 * L1 ways were free). We follow the practice of CacheQuery (Vila et al., PLDI'20,
 * s.4.3: queries are translated into native code with immediate loads serialized
 * by fences; the code is placed so it "does not conflict with the target cache
 * set") and nanoBench (Abel & Reineke, ISPASS'20, s.III-I: keep measurement
 * bookkeeping out of the measured sets; exclude warm-up runs):
 *
 *   - Each stream becomes one generated function. Every access is a fixed block:
 *       mfence; lfence; rdtscp; lfence; mov r8d,eax; mov rax,[imm64 address];
 *       lfence; rdtscp; lfence; sub eax,r8d; mov [r10+disp32],eax
 *     It uses only caller-saved registers (rax rcx rdx r8 r9 r10, the same on
 *     SysV and Win64), no stack, no tables: the only data memory it touches is
 *     the pool lines, the reset/drain lines, and one 4-byte result per access.
 *   - Placement: a line can share the target L2 set only if it shares the target
 *     L1 set (the L2 index contains the L1 index bits, address bits 6..11), so it
 *     is enough that no code or result line sits at the target line index within
 *     its 4 KiB page. We keep a margin of 2 lines on each side (sequential
 *     instruction fetch / prefetch); the generated code jumps over those lines.
 *   - Reset before every repeat, inside the generated code (--reset l1, default):
 *     load the L1-drain lines twice (same L1 set, other L2 sets: evicts any foreign
 *     line from the target L1 set), flush them, flush the pool lines. L1 starts
 *     EMPTY whatever ran before the call; the L2 set keeps only its own state.
 *     (--reset fill does the same with L2-congruent lines, emptying both sets,
 *     but on the Celeron it made L2 outcomes vary between repeats.)
 *   - --reset sync: flushing empties the L2 set's WAYS but not its replacement
 *     state. On the Celeron (bit-PLRU, 2026-11-28) each repeat then started from
 *     the bits the previous repeat left, which depend on the whole stream. So
 *     before the l1 reset, sync brings the set's state to a fixed point, as
 *     CacheQuery does with a reset sequence before every query:
 *       flush pool and reset lines (set empty) -> load W reset lines R0..R(W-1)
 *       (they fill the W ways) -> twice: R1..R(W-1), each after an L1 drain so
 *       it reaches L2 as a hit -> flush the reset lines.
 *     For bit-PLRU (MRU) from ANY start state this leaves exactly R0's way with
 *     its bit set; after the stream's first fill (the leftmost empty way), the
 *     state equals "all bits set" before it. Every load is serialized by lfence
 *     so the fill order (= the way of each line) is the program order. Whatever
 *     the true policy, the reset sequence is identical in every repeat, and the
 *     stream starts from the state that sequence leaves, not from the state the
 *     previous run left. Before the fill, ALL 2W reset lines are loaded and
 *     flushed: 2W misses evict any FOREIGN line (one that is not ours, so no flush
 *     of ours removes it) still in the set, so the fill really starts from an
 *     empty set (2026-11-28: long runs left something behind that changed the
 *     next repeat in 3-8% of streams).
 *   - Placement on huge pages (when the buffer has them): code and results then
 *     have known physical bits 0..20, so the L2 set of every line is known. They
 *     skip every 4 KiB page of the target set's page colour (no line there can
 *     share the target L2 set), the 16 lines just below a target-set line across
 *     page boundaries (the always-on prefetcher runs 1-3 lines ahead, upward) and
 *     4 above, and keep 4 lines from the target L1 index in every page (L1D).
 *     On 4 KiB pages only the L1 rule can be applied (a warning is printed).
 *   - One warm-up repeat is run and discarded (TLB, branch predictor).
 * Each access's latency is in TSC ticks, exactly as the calibration below. */

typedef void (*jit_fn)(void);
static uint8_t  *g_code = NULL, *g_res = NULL;   /* code region (RW/RX toggled), result region */
static size_t    g_code_sz = 1u << 20, g_res_sz = 1u << 18;
static uint32_t *g_slot[1 << 14];                /* result slot of access t (allowed lines only) */
static int       g_nslots = 0;
static int       g_t1 = -1;                      /* target line index within a page = L1 set */
static uintptr_t g_t2 = 0;                       /* target L2 set index (physical bits 6.., huge pages) */
static int       g_jit_huge = 0;                 /* code and results on 2 MiB pages (L2 rule usable) */
static uint8_t  *E, *E_end;                      /* emit pointer */
#define JIT_L1_MARGIN 4                          /* lines kept free on each side of the target L1 index */
#define JIT_L2_BELOW 16                          /* L2 set indices kept free below the target set ...  */
#define JIT_L2_ABOVE 4                           /* ... and above (prefetch runs upward, 1-3 lines)     */

static int line_forbidden(uintptr_t a) {
    int d = (int)((a >> 6) & 63) - g_t1;         /* L1: circular distance of the line index */
    if (d < 0) d = -d;
    if (d > 32) d = 64 - d;
    if (d <= JIT_L1_MARGIN) return 1;
    if (g_jit_huge) {                            /* L2: physical set index known on huge pages */
        uintptr_t m = (uintptr_t)g_l2_sets - 1, s = (a >> 6) & m;
        uintptr_t colors = (uintptr_t)g_l2_sets * 64 / 4096;
        if (colors > 1 && ((a >> 12) & (colors - 1)) == (g_t2 >> 6)) return 1;   /* target-colour page */
        if (((g_t2 - s) & m) <= JIT_L2_BELOW || ((s - g_t2) & m) <= JIT_L2_ABOVE) return 1;
    }
    return 0;
}

static void *alloc_pages(size_t sz) {
#ifdef _WIN32
    return VirtualAlloc(NULL, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static int set_exec(int exec) {                  /* W^X: writable while emitting, executable to run */
#ifdef _WIN32
    DWORD old;
    return VirtualProtect(g_code, g_code_sz, exec ? PAGE_EXECUTE_READ : PAGE_READWRITE, &old) != 0;
#else
    return mprotect(g_code, g_code_sz, exec ? (PROT_READ | PROT_EXEC) : (PROT_READ | PROT_WRITE)) == 0;
#endif
}

static void *alloc_huge(size_t sz) {             /* one 2 MiB-aligned huge-page region, or NULL */
#ifdef _WIN32
    (void)sz; return NULL;
#else
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static int jit_init(char *target_line) {
    g_t1 = (int)(((uintptr_t)target_line >> 6) & 63);
    if (g_huge) {                                /* code and results on their own huge pages */
        size_t hp = (size_t)2 << 20;
        uint8_t *c = alloc_huge(hp), *r = alloc_huge(hp);
        if (c && r) { g_code = c; g_res = r; g_code_sz = hp; g_res_sz = hp; g_jit_huge = 1; }
        else {
#ifndef _WIN32
            if (c) munmap(c, hp);
            if (r) munmap(r, hp);
#endif
        }
    }
    if (!g_jit_huge) {
        g_code = alloc_pages(g_code_sz);
        g_res = alloc_pages(g_res_sz);
        fprintf(stderr, "[warn] jit: code/results on 4 KiB pages: their L2 sets are unknown, only the "
                        "L1 index rule is applied\n");
    }
    if (!g_code || !g_res) { fprintf(stderr, "[err] jit: cannot allocate code/result pages\n"); return 0; }
    g_nslots = 0;
    for (uintptr_t l = (uintptr_t)g_res; l + 64 <= (uintptr_t)g_res + g_res_sz; l += 64) {
        if (line_forbidden(l)) continue;
        for (int i = 0; i < 16 && g_nslots < (int)(sizeof g_slot / sizeof g_slot[0]); i++)
            g_slot[g_nslots++] = (uint32_t *)(l + 4 * i);
    }
    fprintf(stderr, "[jit] target line index %d (page offset 0x%03x), L2 set %lu; code and results keep "
                    "+-%d lines from the L1 index%s; %d result slots\n", g_t1, g_t1 * 64, (unsigned long)g_t2,
            JIT_L1_MARGIN, g_jit_huge ? ", skip target-colour pages and L2 sets -16..+4 (huge pages)" : "",
            g_nslots);
    return 1;
}

static void e_u8(uint8_t x)            { *E++ = x; }
static void e_raw(const char *b, int n) { memcpy(E, b, (size_t)n); E += n; }
static void e_u32(uint32_t x)          { memcpy(E, &x, 4); E += 4; }
static void e_u64(uint64_t x)          { memcpy(E, &x, 8); E += 8; }

/* Make room for an n-byte instruction block that touches no forbidden code line.
 * 5 bytes are always kept free after the block, so a jump (E9 rel32) over the
 * next forbidden run always fits; the skipped bytes are never written. */
static int e_room(size_t n) {
    for (;;) {
        uintptr_t a = (uintptr_t)E, bad = 0;
        if (a + n + 5 > (uintptr_t)E_end) return 0;
        for (uintptr_t l = a & ~(uintptr_t)63; l < a + n + 5; l += 64)
            if (line_forbidden(l)) { bad = l; break; }
        if (!bad) return 1;
        uintptr_t to = bad;
        while (line_forbidden(to)) to += 64;
        e_u8(0xE9); e_u32((uint32_t)(int32_t)(intptr_t)(to - (a + 5)));
        E = (uint8_t *)to;
    }
}

#define EMIT(n, body) do { if (!e_room(n)) return NULL; body; } while (0)
static const char MFENCE[3] = {0x0F, (char)0xAE, (char)0xF0}, LFENCE[3] = {0x0F, (char)0xAE, (char)0xE8},
                  RDTSCP[3] = {0x0F, 0x01, (char)0xF9};

static void e_load_rax(const void *addr) { e_raw("\x48\xA1", 2); e_u64((uint64_t)(uintptr_t)addr); } /* mov rax,[imm64] */
static void e_clflush(const void *addr) {                                      /* mov r9,imm64; clflush [r9] */
    e_raw("\x49\xB9", 2); e_u64((uint64_t)(uintptr_t)addr); e_raw("\x41\x0F\xAE\x39", 4);
}

/* Generate the function for one stream. stream[t] < 0 = "D" (drain L1). */
static jit_fn jit_build(char **blk, int pool, const int *stream, int L) {
    if (L > g_nslots) { fprintf(stderr, "[err] jit: stream of %d accesses > %d result slots\n", L, g_nslots); return NULL; }
    if (!set_exec(0)) return NULL;
    E = g_code; E_end = g_code + g_code_sz;
    while (line_forbidden((uintptr_t)E)) E += 64;
    uint8_t *entry = E;                      /* the function starts here, not at g_code: the first
                                                lines of the region may be kept free for the set */
    uintptr_t rbase = (uintptr_t)g_res;
    EMIT(10, (e_raw("\x49\xBA", 2), e_u64(rbase)));                           /* mov r10, results */
    if (g_reset == 3) {                        /* sync: replacement-state reset of the L2 set */
        int w = g_sync_w;
        if (w < 2 || w > g_l2fill_n || g_l1fill_n < 1) {
            fprintf(stderr, "[err] jit: --reset sync needs %d reset lines and L1-drain lines (have %d, %d)\n",
                    w, g_l2fill_n, g_l1fill_n);
            return NULL;
        }
        for (int i = 0; i < pool; i++) EMIT(14, e_clflush(blk[i]));
        for (int i = 0; i < g_l2fill_n; i++) EMIT(14, e_clflush(g_l2fill[i]));
        EMIT(3, e_raw(MFENCE, 3));
#ifndef CACHEPROBE_SYNC_NO_EVICT                                              /* (A/B experiments only) */
        for (int i = 0; i < g_l2fill_n; i++)                                   /* 2W misses: evict any */
            EMIT(13, (e_load_rax(g_l2fill[i]), e_raw(LFENCE, 3)));             /* foreign line ...     */
        EMIT(3, e_raw(MFENCE, 3));
        for (int i = 0; i < g_l2fill_n; i++) EMIT(14, e_clflush(g_l2fill[i])); /* ... and empty again  */
        EMIT(3, e_raw(MFENCE, 3));                                             /* the set is empty  */
#endif
        for (int i = 0; i < w; i++)                                            /* R_i -> one way each */
            EMIT(13, (e_load_rax(g_l2fill[i]), e_raw(LFENCE, 3)));
        for (int pass = 0; pass < 2; pass++)
            for (int i = 1; i < w; i++) {
                for (int j = 0; j < g_l1fill_n; j++) EMIT(10, e_load_rax(g_l1fill[j]));   /* drain L1 */
                EMIT(6, (e_raw(MFENCE, 3), e_raw(LFENCE, 3)));
                EMIT(13, (e_load_rax(g_l2fill[i]), e_raw(LFENCE, 3)));        /* L2 hit on R_i */
            }
        EMIT(3, e_raw(MFENCE, 3));
        for (int i = 0; i < w; i++)    EMIT(14, e_clflush(g_l2fill[i]));      /* empty again */
        EMIT(3, e_raw(MFENCE, 3));
    }
    if (g_reset > 0) {                         /* reset: fill the set(s) with foreign-free lines ... */
        char **rs = g_reset == 2 ? g_l2fill : g_l1fill;
        int rn = g_reset == 2 ? g_l2fill_n : g_l1fill_n;
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < rn; i++) EMIT(10, e_load_rax(rs[i]));
        EMIT(3, e_raw(MFENCE, 3));
        for (int i = 0; i < rn; i++) EMIT(14, e_clflush(rs[i]));             /* ... then empty them */
    }
    for (int i = 0; i < pool; i++)       EMIT(14, e_clflush(blk[i]));
    EMIT(3, e_raw(MFENCE, 3));
    int prev = -1;
    for (int t = 0; t < L; t++) {
        uint32_t disp = (uint32_t)((uintptr_t)g_slot[t] - rbase);
        if (stream[t] == -2 || stream[t] <= -3) {     /* F: flush the last line; -3-k: flush pool line k */
            int k = stream[t] == -2 ? prev : -stream[t] - 3;
            if (k < 0 || k >= pool) { fprintf(stderr, "[err] jit: flush marker without a valid line\n"); return NULL; }
            EMIT(14, e_clflush(blk[k]));
            EMIT(14, (e_raw(MFENCE, 3), e_raw("\x41\xC7\x82", 3), e_u32(disp), e_u32(0)));  /* result 0 */
            continue;
        }
        if (stream[t] < 0) {                                                   /* D: drain L1      */
            for (int j = 0; j < g_l1fill_n; j++) EMIT(10, e_load_rax(g_l1fill[j]));
            EMIT(14, (e_raw(MFENCE, 3), e_raw("\x41\xC7\x82", 3), e_u32(disp), e_u32(0)));  /* result 0 */
            continue;
        }
        /* Keep the timed block inside ONE code line, so its instructions are all fetched before
         * the first rdtscp. An instruction fetch inside the timed window is timed as part of the
         * access: 2026-11-28, after long junk had evicted the code, the access right after each
         * jump over the forbidden lines (every 80 accesses) read as L2 or DRAM instead of L1. */
        if ((((uintptr_t)E & 63) + 44 > 64)) {
            uintptr_t to = ((uintptr_t)E | 63) + 1;                            /* next line start */
            if (to - (uintptr_t)E >= 5) { e_u8(0xE9); e_u32((uint32_t)(int32_t)(intptr_t)(to - ((uintptr_t)E + 5))); }
            while ((uintptr_t)E < to) e_u8(0x90);                              /* (never executed) */
        }
        EMIT(44, (e_raw(MFENCE, 3), e_raw(LFENCE, 3), e_raw(RDTSCP, 3), e_raw(LFENCE, 3),
                  e_raw("\x41\x89\xC0", 3),                                    /* mov r8d, eax     */
                  e_load_rax(blk[stream[t]]),                                  /* the access       */
                  e_raw(LFENCE, 3), e_raw(RDTSCP, 3), e_raw(LFENCE, 3),
                  e_raw("\x44\x29\xC0", 3),                                    /* sub eax, r8d     */
                  e_raw("\x41\x89\x82", 3), e_u32(disp)));                     /* mov [r10+d], eax */
        prev = stream[t];
    }
    EMIT(1, e_u8(0xC3));                                                       /* ret              */
    const char *dump = getenv("CACHEPROBE_DUMP_CODE");    /* debugging: raw bytes, for objdump -b binary */
    if (dump) { FILE *f = fopen(dump, "wb"); if (f) { fwrite(entry, 1, (size_t)(E - entry), f); fclose(f); } }
    if (!set_exec(1)) return NULL;
#if defined(__GNUC__)
    __builtin___clear_cache((char *)entry, (char *)E);
#endif
    { unsigned a = 0, b, c = 0, d; __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d)); (void)b; (void)d; }
    return (jit_fn)(void *)entry;
}

/* Conditioning traffic for the global-state test: cyclic passes over a region of the
 * buffer (64 MiB in, far from every pool / drain / reset line) that SKIPS every line
 * mapping to the target L2 set, so the target set's contents and replacement state are
 * never touched. Any change in the target set's behaviour after it must therefore come
 * from state shared between sets. Needs huge pages (set bits known).
 * The traffic skips every 4 KiB PAGE that contains a line of the target set, not just that
 * line: the Celeron (prefetch MSR 0x1A4 = 5 leaves some prefetchers on) lost ~8 of 16 L2
 * ways under 512 KiB of traffic with only the exact line skipped, and still 8 with +-2
 * lines skipped -- a prefetcher fetched neighbours of lines we read. Intel's hardware
 * prefetchers do not cross 4 KiB page boundaries, so a page without a target-set line
 * cannot bring one in. The capacity self-test is run under the traffic to check this. */
static int precond_skip(uintptr_t a) {                    /* 1 = never touch this line */
    uintptr_t colors = (uintptr_t)g_l2_sets * 64 / 4096;
    if (colors > 1 && ((a >> 12) & (colors - 1)) == (g_t2 >> 6)) return 1;      /* page holds a target line */
    if ((((uintptr_t)g_t2 - ((a >> 6) & (uintptr_t)(g_l2_sets - 1))) & (uintptr_t)(g_l2_sets - 1)) <= 16) return 1;
    long d = (long)((a >> 6) & (uintptr_t)(g_l2_sets - 1)) - (long)g_t2;
    if (d < 0) d = -d;
    if (d > g_l2_sets / 2) d = g_l2_sets - d;
    return d <= g_pc_margin;
}

static void precond(int kind) {
    if (kind == 0) return;
    size_t l2_bytes = (size_t)g_l2_sets * 64 * 16;           /* W=16 assumed only for sizing */
    volatile char *base = g_buf + (64u << 20);
    if (kind >= 100) {               /* miss:N -- exactly N fresh L2 fills, then flushed */
        static char *ml[4096];
        int n = kind - 100, got = 0;
        for (size_t i = 0; got < n && i < 8192; i++) {
            size_t page = (i * 37) % 8192;                    /* 37 is coprime to 8192 */
            uintptr_t a = (uintptr_t)(base + page * 4096 + 0x100);
            if (!precond_skip(a)) ml[got++] = (char *)a;
        }
        for (int i = 0; i < got; i++) (void)*(volatile char *)ml[i];
        _mm_mfence();
        for (int i = 0; i < got; i++) _mm_clflush(ml[i]);
        _mm_mfence();
        return;
    }
    if (kind == 3) {                 /* reuse: line o, then the line 4 per-set positions back */
        size_t bytes = 4 * l2_bytes, back = (size_t)g_l2_sets * 64 * 4;
        for (size_t o = 0; o < bytes; o += 64) {
            if (!precond_skip((uintptr_t)(base + o))) (void)base[o];
            if (o >= back && !precond_skip((uintptr_t)(base + o - back))) (void)base[o - back];
        }
        _mm_mfence();
        return;
    }
    size_t bytes = kind == 1 ? l2_bytes + l2_bytes / 2 : l2_bytes / 2;
    for (int pass = 0; pass < 4; pass++)
        for (size_t o = 0; o < bytes; o += 64)
        {
            uintptr_t a = (uintptr_t)(base + o);
            uintptr_t colors = (uintptr_t)g_l2_sets * 64 / 4096;      /* page colours of the L2 index */
            if (colors > 1 && ((a >> 12) & (colors - 1)) == (g_t2 >> 6)) continue;  /* page holds a target line */
            /* and never read the 16 lines just below a target line, across page boundaries:
             * the Celeron's always-on prefetcher fetches 1-3 lines ahead of an upward run and
             * does cross 4 KiB pages (sets at line 0 of a page lost ways with the page rule alone) */
            if ((((uintptr_t)g_t2 - ((a >> 6) & (uintptr_t)(g_l2_sets - 1))) & (uintptr_t)(g_l2_sets - 1)) <= 16) continue;
            long d = (long)((a >> 6) & (uintptr_t)(g_l2_sets - 1)) - (long)g_t2;
            if (d < 0) d = -d;
            if (d > g_l2_sets / 2) d = g_l2_sets - d;                 /* circular distance */
            if (d > g_pc_margin) (void)base[o];
        }
    _mm_mfence();
}

/* Same interface and output as run_stream: R measured repeats after one warm-up.
 * pc = conditioning traffic run before every repeat (0 = none). */
static int run_stream_jit(char **blk, int pool, int *stream, int L, int R, int *out, int *out_l1, int s,
                          uint32_t *raw /* optional [R*L] */, int pc) {
    jit_fn fn = jit_build(blk, pool, stream, L);
    if (!fn) return 0;
    for (int t = 0; t < L; t++) out[t] = out_l1[t] = 0;
    precond(pc);
    fn();                                                   /* warm-up, discarded */
    for (int r = 0; r < R; r++) {
        precond(pc);
        fn();
        for (int t = 0; t < L; t++) {
            if (stream[t] < 0) continue;
            uint32_t v = *g_slot[t];
            if (raw) raw[(size_t)r * L + t] = v;
            if (v <= g_thr) out[t]++;
            if (g_tiers && v <= g_thr_l1) out_l1[t]++;
        }
        if (g_dump) {
            fprintf(g_dump, "%d %d", s, r);
            for (int t = 0; t < L; t++) fprintf(g_dump, " %u", stream[t] < 0 ? 0u : *g_slot[t]);
            fputc('\n', g_dump);
        }
    }
    return 1;
}

/* Calibrate the cut-offs with the SAME generated code that measures. Samples:
 *   L1:   repeated accesses to one line            0 0 0 ...
 *   L2:   an access right after an L1 drain        0 D 0 D 0 ...
 *   DRAM: both latencies DRAM has in real streams -- a first touch after the reset
 *         (DRAM row closed, ~200+ ticks on the Celeron) AND a re-access right after
 *         flushing the line (row still open, ~115 ticks):  0 1 2 ...  and  0 F 0 F 0 ...
 *         Calibrating on the slow kind only puts the L2|DRAM cut between the two
 *         DRAM kinds and labels open-row DRAM accesses as L2.
 * The cuts minimise the misclassification rate (sample counts differ per tier).
 * Sets g_thr_l1 / g_thr unless given. */
static int calibrate_tiers_jit(char **blk, int pool) {
    int n = 32, R = 64, Lmax = 2 * n + 1;                  /* longest stream below: 0 (X 0) x n */
    int *sq = malloc(sizeof(int) * Lmax), *o = malloc(sizeof(int) * Lmax), *o1 = malloc(sizeof(int) * Lmax);
    uint32_t *raw = malloc(sizeof(uint32_t) * (size_t)R * Lmax);
    uint64_t *t[3];
    int cnt[3] = {0, 0, 0}, cap[3] = {R * n, R * n, R * (2 * n + 2)}, cnt_rowhit = 0;
    for (int k = 0; k < 3; k++) t[k] = malloc(sizeof(uint64_t) * (size_t)cap[k]);
    uint64_t keep_thr = g_thr, keep_l1 = g_thr_l1;
    g_thr = g_thr_l1 = 0;                                   /* raw timings only here */
    for (int kind = 0; kind < 4; kind++) {
        int L = 0, cls = kind < 2 ? kind : 2;
        if (kind == 0) { for (int i = 0; i <= n; i++) sq[L++] = 0; }
        if (kind == 1) { sq[L++] = 0; for (int i = 0; i < n; i++) { sq[L++] = -1; sq[L++] = 0; } }
        if (kind == 2) { for (int i = 0; i < pool && i < n; i++) sq[L++] = i; }
        if (kind == 3) { sq[L++] = 0; for (int i = 0; i < n; i++) { sq[L++] = -2; sq[L++] = 0; } }
        if (!run_stream_jit(blk, pool, sq, L, R, o, o1, -1, raw, 0)) return 0;
        for (int r = 0; r < R; r++)
            for (int i = 0; i < L; i++) {
                if (sq[i] < 0) continue;
                if (kind != 2 && i == 0) continue;          /* a cold first touch, not this kind */
                if (cnt[cls] < cap[cls]) { t[cls][cnt[cls]++] = raw[(size_t)r * L + i]; cnt_rowhit += kind == 3; }
            }
    }
    g_thr = keep_thr; g_thr_l1 = keep_l1;
    for (int k = 0; k < 3; k++) qsort(t[k], (size_t)cnt[k], sizeof(uint64_t), cmp_u64);
    int e12, e23;
    uint64_t c12 = best_cut(t[0], cnt[0], t[1], cnt[1], &e12), c23 = best_cut(t[1], cnt[1], t[2], cnt[2], &e23);
    if (g_thr_l1 == 0) g_thr_l1 = c12;
    if (g_thr == 0)    g_thr = c23;
    const char *nm[3] = {"L1", "L2", "DRAM"};
    for (int k = 0; k < 3; k++)
        fprintf(stderr, "[calib3] %-4s p1=%llu p50=%llu p99=%llu (generated code, %d samples%s)\n", nm[k],
                (unsigned long long)pct_u64(t[k], cnt[k], 0.01), (unsigned long long)pct_u64(t[k], cnt[k], 0.50),
                (unsigned long long)pct_u64(t[k], cnt[k], 0.99), cnt[k],
                k == 2 ? (cnt_rowhit ? ", cold + flush-reload" : "") : "");
    fprintf(stderr, "[calib3] L1|L2 cut=%llu (%d/%d misclassified)  L2|DRAM cut=%llu (%d/%d)  "
                    "using l1_thr=%llu thr=%llu\n", (unsigned long long)c12, e12, cnt[0] + cnt[1],
            (unsigned long long)c23, e23, cnt[1] + cnt[2], (unsigned long long)g_thr_l1, (unsigned long long)g_thr);
    if (100 * e12 > cnt[0] + cnt[1] || 100 * e23 > cnt[1] + cnt[2])
        fprintf(stderr, "[warn] tiers overlap by more than 1%%\n");
    for (int k = 0; k < 3; k++) free(t[k]);
    free(sq); free(o); free(o1); free(raw);
    return 1;
}

/* Policy-independent capacity self-test: from an empty set, W distinct lines need
 * no eviction, so re-accessing them must hit at that level whatever the policy.
 *   L1: 0..W1-1, 0..W1-1            -> second half all L1
 *   L2: 0..W2-1, D, 0..W2-1         -> second half all L2 (D pushes them out of L1)
 * A failure means something else occupies the set (or the geometry is wrong). */
static int selftest(char **blk, int pool, int W2, int R, int pc) {
    int ok = 1, sq[128], o[128], o1[128];
    for (int lvl = 1; lvl <= 2; lvl++) {
        int W = lvl == 1 ? g_l1_ways : W2, L = 0;
        if (W <= 0 || W > pool || 2 * W + 1 > 128) {
            fprintf(stderr, "[selftest] L%d: skipped (ways=%d, pool=%d)\n", lvl, W, pool);
            continue;
        }
        for (int i = 0; i < W; i++) sq[L++] = i;
        int first = L;
        if (lvl == 2) sq[L++] = -1, first = L;
        for (int i = 0; i < W; i++) sq[L++] = i;
        if (!run_stream_jit(blk, pool, sq, L, R, o, o1, -1, NULL, pc)) return 0;
        int good = 0;
        for (int i = first; i < L; i++) {
            int lvl_hits = lvl == 1 ? o1[i] : o[i] - o1[i];
            good += lvl_hits >= (9 * R) / 10;
        }
        int pass = good == W;
        ok &= pass;
        static const char *pcn[4] = {"", " (with thrash traffic)", " (with fit traffic)", " (with reuse traffic)"};
        char pcbuf[48];
        if (pc >= 100) snprintf(pcbuf, sizeof pcbuf, " (with %d extra misses)", pc - 100);
        fprintf(stderr, "[selftest] L%d capacity: %d/%d lines re-hit in L%d after filling an empty set%s "
                        "-> %s\n", lvl, good, W, lvl, pc >= 100 ? pcbuf : pcn[pc], pass ? "OK" : "FAIL");
    }
    return ok;
}

/* ----- miss-mode trial (distinguishes LRU/SRRIP etc.) -------------------- */
/* With misses in the history the resident set is no longer {b0..b(W-1)}, so a
 * single probe can't isolate the trigger's victim (several blocks may already
 * be gone). Instead we measure the trigger's evicted BLOCK directly: replay the
 * sequence and probe one block in isolation (no probe-cascade), once WITHOUT the
 * trigger and once WITH it. The victim is the block resident before the trigger
 * but gone after. `blk` has `pool` blocks (b0..b(pool-1)); fill is still b0..b(W-1). */
static int seq_resident(char **blk, int W, int pool, int *hist, int L,
                        char *trigger, int use_trigger, char *probe) {
    for (int i = 0; i < pool; i++) _mm_clflush(blk[i]);
    _mm_clflush(trigger);
    _mm_mfence();
    for (int i = 0; i < W; i++) mem_load(blk[i]);          /* fill b0..b(W-1)  */
    _mm_mfence();
    for (int i = 0; i < L; i++) mem_load(blk[hist[i]]);    /* replay (may miss)*/
    _mm_mfence();
    if (use_trigger) { mem_load(trigger); _mm_mfence(); }
    for (int i = 0; i < g_l1fill_n; i++) mem_load(g_l1fill[i]);
    _mm_mfence();
    return time_load(probe) <= g_thr;                      /* 1 = resident (fast) */
}

/* Per-block victim distribution over R repeats (soft label). For each block we
 * measure its residency R times with and without the trigger; the residency
 * DROP when the trigger is added, out[c] = max(0, res_no[c] - res_yes[c]), is
 * how often across the repeats the trigger evicted block c. A deterministic
 * victim gives a one-hot (~R at one block); a nondeterministic one gives a
 * spread. Writing the whole vector (instead of one hard victim) keeps every
 * history and lets the model average out the cache's per-run nondeterminism. */
static void run_miss_counts(char **blk, int W, int pool, int *hist, int L,
                            char *trigger, int R, int *out) {
    static int res_no[1 << 10], res_yes[1 << 10];
    for (int c = 0; c < pool; c++) res_no[c] = res_yes[c] = 0;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < pool; c++) {
            res_no[c]  += seq_resident(blk, W, pool, hist, L, trigger, 0, blk[c]);
            res_yes[c] += seq_resident(blk, W, pool, hist, L, trigger, 1, blk[c]);
        }
    for (int c = 0; c < pool; c++) {
        int drop = res_no[c] - res_yes[c];
        out[c] = drop > 0 ? drop : 0;
    }
}

/* ----- main -------------------------------------------------------------- */
int main(int argc, char **argv) {
    int core = 0, W = 16, pool = 16, R = 16;
    size_t buf_mb = 256;
    const char *in_path = NULL, *out_path = NULL;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--core")      && i+1 < argc) core    = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ways")      && i+1 < argc) W       = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pool")      && i+1 < argc) pool    = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeats")   && i+1 < argc) R       = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--buf-mb")    && i+1 < argc) buf_mb  = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threshold") && i+1 < argc) g_thr   = (uint64_t)strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--l1-fill")   && i+1 < argc) g_l1_want = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-detect")&& i+1 < argc) g_min_detect = atof(argv[++i]);
        else if (!strcmp(argv[i], "--force"))                   g_force = 1;
        else if (!strcmp(argv[i], "--sim"))                     g_sim = 1;
        else if (!strcmp(argv[i], "--miss"))                    g_miss = 1;
        else if (!strcmp(argv[i], "--stream"))                  g_stream = 1;
        else if (!strcmp(argv[i], "--tiers"))                   g_tiers = 1;
        else if (!strcmp(argv[i], "--no-jit"))                  g_jit = 0;
        else if (!strcmp(argv[i], "--reset")     && i+1 < argc) {
            const char *m = argv[++i];
            g_reset = !strcmp(m, "flush") ? 0 : !strcmp(m, "l1") ? 1 : !strcmp(m, "fill") ? 2
                    : !strcmp(m, "sync") ? 3 : -1;
            if (g_reset < 0) { fprintf(stderr, "[err] --reset flush|l1|fill|sync\n"); return 2; }
        }
        else if (!strcmp(argv[i], "--l1-ways")   && i+1 < argc) g_l1_ways = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--l2-sets")   && i+1 < argc) g_l2_sets = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--set")       && i+1 < argc) g_set = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--precond-margin") && i+1 < argc) g_pc_margin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--precond-cycle") && i+1 < argc) {
            char *tok = strtok(argv[++i], ",");
            while (tok && g_pc_n < 64) {
                int k = !strcmp(tok, "none") ? 0 : !strcmp(tok, "thrash") ? 1 : !strcmp(tok, "fit") ? 2
                      : !strcmp(tok, "reuse") ? 3 : -1;
                if (!strncmp(tok, "miss:", 5) && atoi(tok + 5) >= 0 && atoi(tok + 5) <= 4000) k = 100 + atoi(tok + 5);
                if (k < 0) { fprintf(stderr, "[err] --precond-cycle: none|thrash|fit|reuse|miss:N\n"); return 2; }
                g_pc[g_pc_n++] = k; tok = strtok(NULL, ",");
            }
        }
        else if (!strcmp(argv[i], "--l1-thr")    && i+1 < argc) g_thr_l1 = (uint64_t)strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--dump-times")&& i+1 < argc) {
            g_dump = fopen(argv[++i], "w");
            if (!g_dump) { fprintf(stderr, "[err] cannot open %s\n", argv[i]); return 2; }
        }
        else if (!strcmp(argv[i], "--no-flush"))                g_flush = 0;
        else if (!strcmp(argv[i], "--in")        && i+1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--out")       && i+1 < argc) out_path= argv[++i];
        else if (!strcmp(argv[i], "--verbose"))                 g_verbose = 1;
        else { fprintf(stderr, "[err] bad arg: %s\n", argv[i]); return 2; }
    }
    if (!in_path || !out_path) { fprintf(stderr, "[err] need --in and --out\n"); return 2; }
    if (pool < W) pool = W;
    g_sync_w = W;
    if (g_reset == 3 && !g_jit) { fprintf(stderr, "[err] --reset sync needs the generated-code engine\n"); return 2; }
    if (g_tiers && !g_stream) { fprintf(stderr, "[err] --tiers needs --stream\n"); return 2; }
    if (!g_stream) g_jit = 0;                        /* generated code is for stream mode */
    if ((g_tiers || g_jit) && g_l1_want == 0) g_l1_want = 32;  /* drain lines: L2 calibration, D
                                                         marker (>= 2x the L1 ways of any target) */
#ifndef _WIN32
    if (g_stream && g_l1_ways == 0) {                /* L1D ways from sysfs, for the self-test */
        for (int k = 0; k < 4 && g_l1_ways == 0; k++) {
            char path[128], typ[16] = "", lvl[8] = "";
            FILE *f;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/type", core, k);
            if ((f = fopen(path, "r"))) { if (fscanf(f, "%15s", typ) != 1) typ[0] = 0; fclose(f); }
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/level", core, k);
            if ((f = fopen(path, "r"))) { if (fscanf(f, "%7s", lvl) != 1) lvl[0] = 0; fclose(f); }
            if (!strcmp(typ, "Data") && !strcmp(lvl, "1")) {
                snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/ways_of_associativity", core, k);
                if ((f = fopen(path, "r"))) { if (fscanf(f, "%d", &g_l1_ways) != 1) g_l1_ways = 0; fclose(f); }
            }
        }
    }
#endif

    srand(0xC0FFEE);
    pin_and_boost(core);
    if (!alloc_buffer(buf_mb << 20)) return 1;

    /* within-page offset for the target set: cache-line aligned, mid-page */
    size_t offset = ((PAGE / 2) / 64) * 64;

    int need = pool + 1;                 /* blocks[0..pool-1] + one trigger */
    char **poolv = malloc(sizeof(char *) * need);
    if (!g_sim) {
        uint64_t thr_arg = g_thr;        /* 0 unless --threshold was given */
        calibrate(poolv, 0);             /* initial threshold from raw buffer */
        if (g_set >= 0) { if (build_pool_for_set(poolv, need, W, g_set) < need) return 1; }
        else if (find_congruent_pool(poolv, need, W, offset) < need) return 1;
        if (g_jit) {                     /* generated code: calibrate and self-test with it */
            if (g_l1fill_n < 1 || g_l2fill_n < W) {
                fprintf(stderr, "[err] jit: need L1-drain and reset lines (have %d, %d)\n", g_l1fill_n, g_l2fill_n);
                return 1;
            }
            g_t2 = ((uintptr_t)poolv[0] >> 6) & (uintptr_t)(g_l2_sets - 1);   /* before jit_init: placement */
            if (!jit_init(poolv[0])) return 1;
            if (g_verbose) {                 /* addresses within the 2 MiB page = physical bits 0..20 */
                fprintf(stderr, "[addr] pool lines: offset-in-2MiB-page (bits 6..15 | bits 16..20):");
                for (int i = 0; i < need; i++)
                    fprintf(stderr, " %06lx(%lu|%lu)", (unsigned long)((uintptr_t)poolv[i] & 0x1FFFFF),
                            (unsigned long)(((uintptr_t)poolv[i] >> 6) & 1023), (unsigned long)(((uintptr_t)poolv[i] >> 16) & 31));
                fprintf(stderr, "\n[addr] reset lines:");
                for (int i = 0; i < g_l2fill_n; i++)
                    fprintf(stderr, " %06lx", (unsigned long)((uintptr_t)g_l2fill[i] & 0x1FFFFF));
                fprintf(stderr, "\n");
            }
            if (g_pc_n) {
                size_t need_b = (64u << 20) + (32u << 20);   /* traffic regions: reuse 4 MiB, miss:N 32 MiB */
                if (!g_huge || g_bufsz < need_b || (g_l2_sets & (g_l2_sets - 1))) {
                    fprintf(stderr, "[err] --precond-cycle needs huge pages, a power-of-two --l2-sets and "
                                    "--buf-mb >= %zu\n", (need_b >> 20) + 1);
                    return 1;
                }
                fprintf(stderr, "[precond] %d conditions per stream; traffic skips L2 set %lu\n",
                        g_pc_n, (unsigned long)g_t2);
            }
            FILE *dump = g_dump; g_dump = NULL;  /* keep calibration out of --dump-times */
            g_thr = thr_arg;
            if (!calibrate_tiers_jit(poolv, pool)) return 1;
            int ok = selftest(poolv, pool, W, R, 0);
            for (int c = 0; c < g_pc_n; c++)              /* and under every conditioning traffic used */
                if (g_pc[c]) ok &= selftest(poolv, pool, W, R, g_pc[c]);
            g_dump = dump;
            if (!ok && !g_force) {
                fprintf(stderr, "[err] self-test failed: the measured sets are not clean (or the ways "
                                "are wrong). Not measuring; --force overrides.\n");
                return 3;
            }
        } else if (g_tiers) {
            if (g_l1fill_n < 1) { fprintf(stderr, "[err] --tiers: no L1-flush lines found\n"); return 1; }
            g_thr = thr_arg;             /* keep an explicit --threshold; else re-derive it */
            calibrate_tiers(poolv[0]);   /* sets g_thr_l1 and g_thr (unless given) */
        } else {
            calibrate(poolv, need);      /* refine threshold on real pool */
        }
    } else {
        for (int i = 0; i < need; i++) poolv[i] = candidate((size_t)i, offset);
        fprintf(stderr, "[sim] software tree-PLRU oracle (no hardware measurement)\n");
    }
    char *trigger = poolv[pool];         /* a congruent block outside [0,pool) */
    /* g_l1fill was built inside find_congruent_pool (same L1 set, other L2 set). */

    FILE *fin = fopen(in_path, "r");
    if (!fin) { fprintf(stderr, "[err] cannot open %s\n", in_path); return 1; }
    FILE *fout = fopen(out_path, "w");
    if (!fout) { fprintf(stderr, "[err] cannot open %s\n", out_path); return 1; }

    int N = 0;
    if (fscanf(fin, "%d", &N) != 1) { fprintf(stderr, "[err] bad header\n"); return 1; }
    enum { MAX_STREAM = 16384 };           /* = result slots of the generated code (g_slot) */
    int *hist = malloc(sizeof(int) * MAX_STREAM);

    for (int s = 0; s < N; s++) {
        int L = 0;
        if (fscanf(fin, "%d", &L) != 1) { fprintf(stderr, "[err] bad L at %d\n", s); return 1; }
        if (L < 0 || L > MAX_STREAM) {     /* never truncate: the rest of the line would be read as
                                              the next stream */
            fprintf(stderr, "[err] stream %d has %d accesses; the limit is %d\n", s, L, MAX_STREAM);
            return 1;
        }
        for (int i = 0; i < L; i++) {
            if (fscanf(fin, "%d", &hist[i]) != 1) { fprintf(stderr, "[err] bad hist\n"); return 1; }
            if (g_stream && hist[i] == -1 && g_l1fill_n > 0) continue;   /* "D": drain L1 */
            if (g_jit && hist[i] == -2) continue;                        /* "F": flush last line */
            if (g_jit && hist[i] <= -3 && -hist[i] - 3 < pool) continue; /* "Xk": flush pool line k */
            if (hist[i] < 0 || hist[i] >= pool) hist[i] = 0;
        }
        if (g_stream) {
            /* per-access hit counts over R repeats (hit = fast/resident).
             * --tiers writes "nL1,nHit" per access instead (L2 = nHit - nL1). */
            static int hc[MAX_STREAM], l1c[MAX_STREAM];
            for (int c = 0; c < (g_pc_n ? g_pc_n : 1); c++) {   /* --precond-cycle: a line per condition */
                int pc = g_pc_n ? g_pc[c] : 0;
                if (g_jit) { if (!run_stream_jit(poolv, pool, hist, L, R, hc, l1c, s, NULL, pc)) return 1; }
                else       run_stream(poolv, pool, hist, L, R, hc, l1c, s);
                for (int t = 0; t < L; t++) {
                    if (hist[t] < 0)  fputs(hist[t] == -1 ? "D" : hist[t] == -2 ? "F" : "X", fout);  /* markers */
                    else if (g_tiers) fprintf(fout, "%d,%d", l1c[t], hc[t]);
                    else              fprintf(fout, "%d", hc[t]);
                    fputc(t + 1 < L ? ' ' : '\n', fout);
                }
            }
        } else if (g_miss) {
            /* soft victim distribution over the pool blocks (counts out of R) */
            static int cnt[1 << 10];
            run_miss_counts(poolv, W, pool, hist, L, trigger, R, cnt);
            for (int c = 0; c < pool; c++) fprintf(fout, "%d%c", cnt[c], c + 1 < pool ? ' ' : '\n');
        } else {
            for (int r = 0; r < R; r++)
                fprintf(fout, "%d%c", run_trial(poolv, W, hist, L, trigger), r + 1 < R ? ' ' : '\n');
        }
        if (g_verbose && (s % 2000 == 0))
            fprintf(stderr, "[run] %d/%d histories\n", s, N);
    }

    fclose(fin); fclose(fout);
    if (g_dump) fclose(g_dump);
    free(hist); free(poolv);
    fprintf(stderr, "[done] wrote %d histories x %d repeats to %s\n", N, R, out_path);
#ifdef _WIN32
    VirtualFree(g_buf, 0, MEM_RELEASE);
#else
    munmap(g_buf, g_bufsz);
#endif
    return 0;
}
