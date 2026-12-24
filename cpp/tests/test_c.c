/* single-process test of libbhgen from C, built with -ffast-math on purpose.
   usage: test_c DATASET [EXPECTED_CHECKSUM_HEX] */
#include "bhgen.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    if (!bhgen_selftest()) { printf("selftest FAILED: %016" PRIx64 " != %016" PRIx64 "\n", bhgen_selftest_checksum(), bhgen_selftest_golden()); return 1; }
    printf("selftest ok\n");
    bhgen_dataset* d = bhgen_open(argv[1]);
    if (!d) return 1;
    const uint64_t n = bhgen_total(d), nb = bhgen_num_blocks(d);
    double* full = malloc(sizeof(double) * 7 * n);
    double* part = malloc(sizeof(double) * 7 * n);
    double* all = malloc(sizeof(double) * 7 * nb);
    int fail = 0;

    /* (a) whole data set in one call */
    bhgen_generate_serial(d, 0, n, full, 0);
    const uint64_t h = bhgen_checksum(full, 0, n, 0);
    printf("(a) serial:  checksum %016" PRIx64 "\n", h);
    if (argc > 2 && h != strtoull(argv[2], NULL, 16)) { printf("    != expected %s\n", argv[2]); fail = 1; }
    {   /* 2.1: compare with the checksum the data set declares (if any) */
        const int r = bhgen_check(d, h);
        printf("    bhgen_check: %d (%s)\n", r, r == 0 ? "matches the file" : r < 0 ? "file declares none" : "MISMATCH");
        if (r > 0) fail = 1;
    }

    /* (b) 3 uneven "ranks", each cut into 7 uneven chunks run serially (nthreads = 1),
           owned moments concatenated in order */
    uint64_t cut[4] = {0, n / 9, (4 * n) / 9, n}, filled = 0;
    for (int r = 0; r < 3; ++r) {
        const uint64_t lo = cut[r], hi = cut[r + 1];
        for (int c = 0; c < 7; ++c) {
            const uint64_t a = lo + (hi - lo) * c * c / 49, e = lo + (hi - lo) * (c + 1) * (c + 1) / 49;
            uint64_t b0, b1;
            bhgen_owned_blocks(d, a, e, &b0, &b1);
            if (b1 > b0 && b0 != filled) { printf("    block order broken\n"); fail = 1; }
            bhgen_generate_local(d, a, e, part + 7 * a, all + 7 * b0, 1);
            if (b1 > b0) filled = b1;
        }
    }
    uint64_t onepass = 0;   /* one range with bhgen_finalize, two with bhgen_finalize_checksum */
    for (int r = 0; r < 3; ++r) {
        uint64_t h = 0;
        if (r == 1) { bhgen_finalize(d, all, cut[r], cut[r + 1], part + 7 * cut[r], 1); h = bhgen_checksum(part + 7 * cut[r], cut[r], cut[r + 1], 1); }
        else if (bhgen_finalize_checksum(d, all, cut[r], cut[r + 1], part + 7 * cut[r], 1, &h)) fail = 1;
        onepass += h;
    }
    printf("(b) chunked: checksum %016" PRIx64 ", bytes %s\n", bhgen_checksum(part, 0, n, 1),
           memcmp(part, full, sizeof(double) * 7 * n) ? "DIFFER" : "identical");
    if (onepass != bhgen_checksum(part, 0, n, 1)) { printf("    bhgen_finalize_checksum DIFFERS\n"); fail = 1; }
    if (memcmp(part, full, sizeof(double) * 7 * n)) fail = 1;

    /* (c) a sub-range alone */
    const uint64_t lo = n / 3 + 17, hi = n - n / 5;
    bhgen_generate_serial(d, lo, hi, part, 2);
    printf("(c) subrange [%" PRIu64 ", %" PRIu64 "): %s\n", lo, hi,
           memcmp(part, full + 7 * lo, sizeof(double) * 7 * (hi - lo)) ? "DIFFER" : "identical");
    if (memcmp(part, full + 7 * lo, sizeof(double) * 7 * (hi - lo))) fail = 1;

    bhgen_close(d);
    free(full); free(part); free(all);
    printf(fail ? "FAILED\n" : "ok\n");
    return fail;
}
