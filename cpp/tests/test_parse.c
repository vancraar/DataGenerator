/* strict parsing and checksum verification of libbhgen 2.1 (single process).
   usage: test_parse TMPDIR */
#include "bhgen.h"
#include <inttypes.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* G = "G 0x1.4429028df5e05p-48\n";
static const char* SEED = "seed 13579\n";
static const char* SYS = "system 0 1000 0x1p+12 0x1p+3 0x0p+0 0x0p+0 0x0p+0 0x0p+0 0x0p+0 0x0p+0 0x0p+0 1 1\n";
static char dir[512];
static int fails = 0;

static bhgen_dataset* open_text(const char* name, const char* text) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s.sys", dir, name);
    FILE* f = fopen(path, "w");
    fputs(text, f);
    fclose(f);
    return bhgen_open(path);
}

/* a file that must be rejected */
static void bad(const char* name, const char* text) {
    bhgen_dataset* d = open_text(name, text);
    printf("  %-22s %s\n", name, d ? "ACCEPTED (wrong)" : "rejected (ok)");
    if (d) { fails++; bhgen_close(d); }
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    snprintf(dir, sizeof dir, "%s", argv[1]);
    char t[4096];
    printf("libbhgen %s (header %d.%d.%d)\n", bhgen_version(), BHGEN_VERSION_MAJOR, BHGEN_VERSION_MINOR, BHGEN_VERSION_PATCH);
    char expected_version[32];
    snprintf(expected_version, sizeof(expected_version), "%d.%d.%d",
             BHGEN_VERSION_MAJOR, BHGEN_VERSION_MINOR, BHGEN_VERSION_PATCH);
    if (strcmp(bhgen_version(), expected_version)) { printf("version mismatch\n"); fails++; }

    /* --- files that must be rejected (the message goes to stderr) */
    snprintf(t, sizeof t, "%s%s%sfoo 1\n", G, SEED, SYS);                 bad("unknown_tag", t);
    snprintf(t, sizeof t, "G 0x1.44290p\n%s%s", SEED, SYS);               bad("truncated_exponent", t);
    snprintf(t, sizeof t, "G 0x1.4429028dfZ\n%s%s", SEED, SYS);           bad("bad_number", t);
    snprintf(t, sizeof t, "G 1,5\n%s%s", SEED, SYS);                      bad("comma_decimal", t);
    snprintf(t, sizeof t, "%s%ssystem 0 1000 0x1p+12 0x1p+3 0x0p+0 0 0 0 0 0 0 1\n", G, SEED); bad("truncated_line", t);
    snprintf(t, sizeof t, "%s%ssystem 0 1000 0x1p+12 0x1p+3 0x0p+0 0 0 0 0 0 0 1 1 7\n", G, SEED); bad("extra_token", t);
    snprintf(t, sizeof t, "%s%ssystem 0 1000 0x1p+12 0x1p+3 0x0p+0 0 0 0 0 0 0 1 2\n", G, SEED); bad("flag_2", t);
    snprintf(t, sizeof t, "%s%ssystem 0 -5 0x1p+12 0x1p+3 0x0p+0 0 0 0 0 0 0 1 1\n", G, SEED); bad("negative_n", t);
    snprintf(t, sizeof t, "%sseed 12x\n%s", G, SYS);                       bad("bad_seed", t);
    snprintf(t, sizeof t, "%s%s", G, SYS);                                 bad("missing_seed", t);
    snprintf(t, sizeof t, "%s%s", G, SEED);                                bad("no_systems", t);
    snprintf(t, sizeof t, "%s%s%s%s", G, G, SEED, SYS);                    bad("repeated_G", t);
    snprintf(t, sizeof t, "n 999\n%s%s%s", G, SEED, SYS);                  bad("n_mismatch", t);
    snprintf(t, sizeof t, "format bhgen-plummer-3\n%s%s%s", G, SEED, SYS); bad("unknown_format", t);
    snprintf(t, sizeof t, "checksum 846c790bf295111\n%s%s%s", G, SEED, SYS); bad("checksum_15_digits", t);
    snprintf(t, sizeof t, "checksum 846c790bf295111g\n%s%s%s", G, SEED, SYS); bad("checksum_not_hex", t);
    snprintf(t, sizeof t, "%s%s%ssystem 5 10 0x1p+12 0x1p+3 0x0p+0 0 0 0 0 0 0 1 1\n", G, SEED, SYS); bad("not_consecutive", t);

    /* --- accepted: legacy file (no format / n / checksum) and a v2.1 file; comments and blank lines */
    snprintf(t, sizeof t, "# legacy\n\n%s%s%s", G, SEED, SYS);
    bhgen_dataset* old = open_text("legacy", t);
    snprintf(t, sizeof t, "# v2.1\nformat bhgen-plummer-2\nn 1000  # bodies\nchecksum 0x0123456789abcdef\n%s%s%s", G, SEED, SYS);
    bhgen_dataset* neu = open_text("v21", t);
    if (!old || !neu) { printf("valid file rejected\n"); return 1; }
    int has = 7;
    uint64_t e = bhgen_expected_checksum(old, &has);
    printf("  legacy: format %d, has checksum %d\n", bhgen_format(old), has);
    if (bhgen_format(old) != 0 || has != 0 || e != 0) fails++;
    e = bhgen_expected_checksum(neu, &has);
    printf("  v2.1:   format %d, has checksum %d, %016" PRIx64 "\n", bhgen_format(neu), has, e);
    if (bhgen_format(neu) != BHGEN_FORMAT || has != 1 || e != 0x0123456789abcdefull || bhgen_total(neu) != 1000) fails++;

    /* --- bhgen_check: match, mismatch, no declared value */
    int r0 = bhgen_check(neu, 0x0123456789abcdefull), r1 = bhgen_check(neu, 0x0123456789abcdeeull), r2 = bhgen_check(old, 42);
    printf("  check: match %d, mismatch %d, legacy %d\n", r0, r1, r2);
    if (r0 != 0 || r1 != 1 || r2 != -1) fails++;
    /* --- a host that switched LC_NUMERIC to a decimal comma must parse the same numbers */
    const double g_c = bhgen_G(neu);
    if (setlocale(LC_ALL, "de_DE.UTF-8") || setlocale(LC_ALL, "de_DE.utf8")) {
        snprintf(t, sizeof t, "%s%s%s", G, SEED, SYS);   /* written while the C locale was active */
        bhgen_dataset* de = open_text("locale_de", t);
        const int same = de && bhgen_G(de) == g_c;
        printf("  de_DE locale: %s\n", same ? "same G (ok)" : "DIFFERENT");
        if (!same) fails++;
        if (de) bhgen_close(de);
        setlocale(LC_ALL, "C");
    } else {
        printf("  de_DE locale not installed, locale test skipped\n");
    }
    bhgen_close(old);
    bhgen_close(neu);
    printf(fails ? "FAILED (%d)\n" : "ok\n", fails);
    return fails != 0;
}
