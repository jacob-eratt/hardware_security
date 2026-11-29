/* prefetch_probe2.c -- does reading MOST of a 4 KiB page bring in the lines we skipped?
 *
 * Target A = line 32 of a page (offset 0x800), like our measured set. Each pattern reads
 * the lines of A's page except a skipped window around A, `passes` times; then, after a
 * wait, times ONE line of the skipped window (one probe per trial). Also a long
 * sequential scan over many pages that skips line 32 of every page, like our
 * conditioning traffic. Buffer on 2 MiB huge pages; flushes everything first.
 * Usage: prefetch_probe2 <l1_thr> <l2_thr>
 */
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <x86intrin.h>

static inline uint64_t time_load(volatile char *p) {
    unsigned aux;
    _mm_mfence(); _mm_lfence();
    uint64_t t0 = __rdtscp(&aux); _mm_lfence();
    (void)*p;
    _mm_lfence();
    uint64_t t1 = __rdtscp(&aux); _mm_lfence();
    return t1 - t0;
}
static void spin(uint64_t cyc) { uint64_t t = __rdtsc(); while (__rdtsc() - t < cyc) _mm_pause(); }

#define T 64
static char *buf;
static volatile char *page;     /* the page holding A */

/* skip = lines on each side of line 32 left unread; pages = how many consecutive pages
 * are scanned (A's page is the first); passes = repetitions of the scan */
static void run(const char *name, int skip, int pages, int passes, int only_low_half, uint64_t l1t, uint64_t l2t) {
    printf("== %s\n", name);
    int probe_offs[] = {0, -1, 1, -skip, skip};
    for (int pi = 0; pi < 5; pi++) {
        int po = probe_offs[pi];
        if (pi >= 3 && skip == 0) continue;
        if (pi > 0 && (po < -skip || po > skip)) continue;
        int n1 = 0, n2 = 0;
        for (int t = 0; t < T; t++) {
            for (int pg = 0; pg < pages; pg++)
                for (int l = 0; l < 64; l++) _mm_clflush((char *)page + pg * 4096 + l * 64);
            _mm_mfence();
            spin(20000);
            for (int p = 0; p < passes; p++)
                for (int pg = 0; pg < pages; pg++)
                    for (int l = 0; l < 64; l++) {
                        if (l >= 32 - skip && l <= 32 + skip) continue;        /* the skipped window */
                        if (only_low_half && l > 31) continue;
                        (void)page[pg * 4096 + l * 64];
                    }
            _mm_mfence();
            spin(5000);
            uint64_t d = time_load(page + (32 + po) * 64);
            if (d <= l1t) n1++; else if (d <= l2t) n2++;
        }
        printf("   probe line 32%+d (skipped): in L1 %2d/%d, in L2 %2d/%d%s\n", po, n1, T, n2, T,
               (n1 + n2) > T / 8 ? "   <-- BROUGHT IN" : "");
    }
}

int main(int argc, char **argv) {
    uint64_t l1t = argc > 1 ? strtoull(argv[1], 0, 10) : 58, l2t = argc > 2 ? strtoull(argv[2], 0, 10) : 94;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs); sched_setaffinity(0, sizeof cs, &cs);
    size_t sz = 4u << 20;
    buf = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap hugetlb"); return 1; }
    memset(buf, 1, sz);
    page = buf + (1u << 20);
    for (volatile uint64_t k = 0; k < 300000000ull; k++);
    run("page minus line 32, 1 pass",                       0,   1, 1, 0, l1t, l2t);
    run("page minus line 32, 4 passes",                     0,   1, 4, 0, l1t, l2t);
    run("page minus lines 30..34, 4 passes",                2,   1, 4, 0, l1t, l2t);
    run("page minus lines 24..40, 4 passes",                8,   1, 4, 0, l1t, l2t);
    run("only lines 0..31 of the page, 4 passes",           0,   1, 4, 1, l1t, l2t);
    run("128-page scan minus line 32 of each, 4 passes",    0, 128, 4, 0, l1t, l2t);
    run("128-page scan minus lines 30..34 of each, 4 passes", 2, 128, 4, 0, l1t, l2t);
    return 0;
}
