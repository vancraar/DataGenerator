/* MPI test of libbhgen (built with -ffast-math on purpose).
   usage: mpirun test_mpi DATASET [even|uneven|empty]   (empty: rank 0 has no bodies)
   Exit code: 0 ok, 4 if bhgen_mpi_verify reports a mismatch (the data set declares another checksum). */
#include "bhgen_mpi.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (!bhgen_selftest()) { fprintf(stderr, "rank %d: selftest FAILED\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    bhgen_dataset* d = bhgen_open(argv[1]);
    if (!d) MPI_Abort(MPI_COMM_WORLD, 1);
    const int uneven = argc > 2 && !strcmp(argv[2], "uneven");
    const uint64_t n = bhgen_total(d);
    const int empty = argc > 2 && !strcmp(argv[2], "empty") && size > 1;
    #define CUT(r) (empty ? ((r) ? n * ((r) - 1) / (size - 1) : 0) : uneven ? (uint64_t)((__uint128_t)n * (r) * (r) / ((uint64_t)size * size)) : n * (r) / size)
    const uint64_t lo = CUT(rank), hi = CUT(rank + 1);
    double* buf = malloc(sizeof(double) * 7 * (hi - lo) + 8);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    int e = bhgen_mpi_generate(d, MPI_COMM_WORLD, lo, hi, buf, 0);
    double t = MPI_Wtime() - t0, tmax;
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    uint64_t h = 0;
    const int v = bhgen_mpi_verify(d, MPI_COMM_WORLD, buf, lo, hi, 0, &h);
    int vmin, vmax;   /* the answer must be the same on every rank */
    MPI_Allreduce(&v, &vmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&v, &vmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (vmin != vmax) { if (!rank) printf("verify differs between ranks\n"); e = 9; }
    /* generation and verification in one call: same states, same checksum, same answer */
    double* one = malloc(sizeof(double) * 7 * (hi - lo) + 8);
    uint64_t h1 = 0; int v1 = 7;
    bhgen_prefer_large_pages(one, sizeof(double) * 7 * (hi - lo));
    int diff = bhgen_mpi_generate_verify(d, MPI_COMM_WORLD, lo, hi, one, 0, &h1, &v1) != 0 || h1 != h || v1 != v ||
               memcmp(one, buf, sizeof(double) * 7 * (hi - lo)) != 0;
    MPI_Allreduce(MPI_IN_PLACE, &diff, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (diff) { if (!rank) printf("bhgen_mpi_generate_verify DIFFERS\n"); e = 9; }
    free(one);
    /* a broken tiling must be rejected on every rank */
    int bad = bhgen_mpi_generate(d, MPI_COMM_WORLD, lo, hi == n ? hi : hi + 1, buf, 0);
    if (!rank) printf("C/MPI: %d ranks %s, %" PRIu64 " bodies, %.3f s, checksum %016" PRIx64 ", rc %d, bad tiling rc %d, verify %d\n",
                      size, empty ? "empty" : uneven ? "uneven" : "even", n, tmax, h, e, bad, v);
    if (e == 0 && v > 0) e = 4;
    free(buf);
    bhgen_close(d);
    MPI_Finalize();
    return e;
}
