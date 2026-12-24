// bhgen_mpi - MPI driver for bhgen.hpp (libbhgen 2.4)
//
//   mpirun -n P bhgen_mpi DATASET [--out FILE.bin] [--uneven] [--reps R]
//
// Every rank generates its own id range (even split, or uneven with --uneven),
// the owned block moments are all-gathered in rank order, the correction is
// applied locally. With --out every rank writes its range at offset 56*lo with
// MPI_File_write_at_all (one shared PEPC binary file). Prints per-phase times
// (max over ranks) and an order-dependent checksum of the whole data set
// (FNV-1a over each rank's bytes, combined in rank order), so runs on
// different machines and rank counts can be compared without writing files.
#include "bhgen.hpp"

#include <mpi.h>
#include <cstring>
#include <memory>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace bhgen;

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 2) { if (!rank) std::fprintf(stderr, "usage: %s DATASET [--out F] [--uneven] [--reps R]\n", argv[0]); MPI_Abort(MPI_COMM_WORLD, 1); }
    const char* out = nullptr; bool uneven = false; int reps = 1;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!std::strcmp(argv[i], "--uneven")) uneven = true;
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    if (!selftest()) { std::fprintf(stderr, "rank %d: bhgen selftest FAILED (compiler/flags change results; use -ffp-contract=off)\n", rank); MPI_Abort(MPI_COMM_WORLD, 3); }
    Dataset d;
    try { d = read_dataset(argv[1]); }  // small text file, read by every rank
    catch (const std::exception& e) { if (!rank) std::fprintf(stderr, "bhgen: %s\n", e.what()); MPI_Abort(MPI_COMM_WORLD, 2); }

    auto cut = [&](int r) -> std::uint64_t {
        if (uneven) return d.total * std::uint64_t(r) * std::uint64_t(r) / (std::uint64_t(size) * size);
        return d.total * std::uint64_t(r) / std::uint64_t(size);
    };
    const std::uint64_t lo = cut(rank), hi = cut(rank + 1);
    const auto [b0, b1] = owned_blocks(d, lo, hi);

    // uninitialised: generate_local touches every page first, with the threads that use it later
    const std::size_t doubles = std::size_t(RECORD) * (hi - lo);
    const std::unique_ptr<double[]> storage(new double[doubles]);
    double* const buf = storage.get();
    prefer_large_pages(buf, doubles * sizeof(double));
    std::vector<Moments> mine(b1 - b0), all(d.blocks);
    // block counts per rank for Allgatherv (in units of Moments = 7 doubles)
    int my_count = int(b1 - b0);
    std::vector<int> counts(size), displs(size);
    MPI_Allgather(&my_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 1; r < size; ++r) displs[r] = displs[r - 1] + counts[r - 1];
    if (displs[size - 1] + counts[size - 1] != int(d.blocks)) { if (!rank) std::fprintf(stderr, "block count mismatch\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
    MPI_Datatype MOM;
    MPI_Type_contiguous(7, MPI_DOUBLE, &MOM);
    MPI_Type_commit(&MOM);

    double tg = 1e30, ta = 1e30, tf = 1e30;
    for (int it = 0; it < reps; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        generate_local(d, lo, hi, buf, mine.data());
        double t1 = MPI_Wtime();
        MPI_Allgatherv(mine.data(), my_count, MOM, all.data(), counts.data(), displs.data(), MOM, MPI_COMM_WORLD);
        double t2 = MPI_Wtime();
        finalize(d, all.data(), lo, hi, buf);
        double t3 = MPI_Wtime();
        double loc[3] = {t1 - t0, t2 - t1, t3 - t2}, mx[3];
        MPI_Reduce(loc, mx, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (!rank) { tg = std::min(tg, mx[0]); ta = std::min(ta, mx[1]); tf = std::min(tf, mx[2]); }
    }

    // partition-independent checksum (sum of per-body hashes mod 2^64)
    const double tc0 = MPI_Wtime();
    std::uint64_t h = checksum(buf, lo, hi), all_h = 0;
    double tc = MPI_Wtime() - tc0;
    MPI_Allreduce(MPI_IN_PLACE, &tc, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Reduce(&h, &all_h, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    double tw = 0;
    if (out) {
        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, out, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
        MPI_File_set_size(fh, 0);
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        // write in pieces below 2 GiB (int count limit)
        const std::size_t chunk = std::size_t(1) << 27;  // doubles = 1 GiB
        std::size_t done = 0;
        const int rounds_local = int((doubles + chunk - 1) / chunk);
        int rounds = 0;
        MPI_Allreduce(&rounds_local, &rounds, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        for (int r = 0; r < rounds; ++r) {
            const std::size_t n = done < doubles ? std::min(chunk, doubles - done) : 0;
            MPI_File_write_at_all(fh, MPI_Offset((RECORD * lo + done) * sizeof(double)), buf + done, int(n), MPI_DOUBLE, MPI_STATUS_IGNORE);
            done += n;
        }
        MPI_File_close(&fh);
        tw = MPI_Wtime() - t0;
    }

    if (!rank) {
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        char host[MPI_MAX_PROCESSOR_NAME]; int len; MPI_Get_processor_name(host, &len);
        std::printf("ranks %d threads/rank %d split %s bodies %llu blocks %llu (rank0 on %s)\n", size, threads,
                    uneven ? "uneven" : "even", (unsigned long long)d.total, (unsigned long long)d.blocks, host);
        std::printf("generate %.3f s  allgather %.4f s  finalize %.3f s  total %.3f s  checksum %.3f s  (max over ranks, best of %d)\n",
                    tg, ta, tf, tg + ta + tf, tc, reps);
        if (out) std::printf("write %.3f s -> %s\n", tw, out);
        std::printf("checksum %016llx\n", (unsigned long long)all_h);
        const int r = check_checksum(d, all_h);
        if (r > 0) { std::fprintf(stderr, "CHECKSUM MISMATCH: %s declares %016llx\n", argv[1], (unsigned long long)d.expected_checksum); MPI_Abort(MPI_COMM_WORLD, 4); }
        std::printf(r < 0 ? "checksum not verified (the data set declares none)\n" : "checksum matches the data set file\n");
    }
    MPI_Type_free(&MOM);
    MPI_Finalize();
    return 0;
}
