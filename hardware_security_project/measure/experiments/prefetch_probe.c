/* prefetch_probe.c -- which neighbouring lines does the CPU bring in by itself?
 *
 * For each trigger pattern and each probe offset (in 64-B lines from the trigger base A):
 *   flush the whole region, mfence; run the trigger loads; wait ~5000 cycles so any
 *   prefetch completes; time ONE probe line (one probe per trial, so a probe can never
 *   cause the prefetch it measures). Repeated T times; reports how often the probe line
 *   was found in L1 / L2 (i.e. brought in without being accessed).
 * A sits at line 32 of a 4 KiB page (offset 0x800), so offsets >= +32 are in the NEXT
 * page and offsets < -32 in the previous one. Buffer on 2 MiB huge pages.
 * Usage: prefetch_probe <l1_thr> <l2_thr>     (latency cut-offs in TSC ticks)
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

#define LO (-8)
#define HI 40
#define T 64

int main(int argc, char **argv) {
    uint64_t l1_thr = argc > 1 ? strtoull(argv[1], 0, 10) : 58, l2_thr = argc > 2 ? strtoull(argv[2], 0, 10) : 94;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs); sched_setaffinity(0, sizeof cs, &cs);
    size_t sz = 4u << 20;
    char *buf = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap hugetlb"); return 1; }
    memset(buf, 1, sz);
    volatile char *A = buf + (1u << 20) + 0x800;          /* line 32 of a page, 1 MiB into the buffer */

    struct { const char *name; int n; int stride; } pat[] = {
        {"control: no trigger",        0,   0},
        {"single load at A",           1,   0},
        {"4 sequential (A..A+3)",      4,  64},
        {"16 sequential (A..A+15)",   16,  64},
        {"8 at stride 128 B",          8, 128},
        {"8 at stride 256 B",          8, 256},
        {"4 descending (A..A-3)",      4, -64},
    };
    int npat = (int)(sizeof pat / sizeof pat[0]);
    for (volatile uint64_t k = 0; k < 300000000ull; k++);  /* settle the clock */

    for (int pi = 0; pi < npat; pi++) {
        printf("== %s\n", pat[pi].name);
        for (int off = LO; off <= HI; off++) {
            int accessed = 0;
            for (int i = 0; i < pat[pi].n; i++)
                if ((long)i * pat[pi].stride == (long)off * 64) accessed = 1;
            int n1 = 0, n2 = 0;
            for (int t = 0; t < T; t++) {
                for (int o = LO - 16; o <= HI + 16; o++) _mm_clflush((char *)A + (long)o * 64);
                _mm_mfence();
                spin(20000);
                for (int i = 0; i < pat[pi].n; i++) (void)A[(long)i * pat[pi].stride];
                _mm_mfence();
                spin(5000);
                uint64_t d = time_load(A + (long)off * 64);
                if (d <= l1_thr) n1++; else if (d <= l2_thr) n2++;
            }
            if (accessed) continue;                         /* a trigger line itself: not a prefetch */
            if (n1 + n2 > T / 8)
                printf("   offset %+3d lines%s: in L1 %2d/%d, in L2 %2d/%d\n", off,
                       off >= 32 ? " (next page)" : off < -32 ? " (prev page)" : "", n1, T, n2, T);
        }
    }
    return 0;
}
