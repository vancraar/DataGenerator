// bhgen_mpi_c.cpp - MPI layer of libbhgen. Compiled only by the Makefile, with fixed flags.
// keep the C++ bindings of Open MPI / MPICH out (they need libmpi_cxx)
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include "bhgen_mpi.h"

#include <cstdint>
#include <vector>

// Final states of [lo, hi). hash != nullptr: also the checksum of the range, in the pass of the correction.
static int generate(const bhgen_dataset* d, MPI_Comm comm, uint64_t lo, uint64_t hi, double* buf, int nthreads,
                    uint64_t* hash) {
    int size, rank;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    // check that the ranges tile [0, total) in rank order
    uint64_t mine[2] = {lo, hi};
    std::vector<uint64_t> r(2 * std::size_t(size));
    MPI_Allgather(mine, 2, MPI_UINT64_T, r.data(), 2, MPI_UINT64_T, comm);
    uint64_t expect = 0;
    for (int i = 0; i < size; ++i) {
        if (r[2 * i] != expect || r[2 * i + 1] < r[2 * i]) return 2;
        expect = r[2 * i + 1];
    }
    if (expect != bhgen_total(d)) return 2;

    uint64_t b0, b1;
    bhgen_owned_blocks(d, lo, hi, &b0, &b1);
    const uint64_t nb = bhgen_num_blocks(d);
    if (nb == 0) {
        const int e = bhgen_generate_local(d, lo, hi, buf, nullptr, nthreads);
        if (!e && hash) *hash = bhgen_checksum(buf, lo, hi, nthreads);
        return e;
    }
    std::vector<double> own(BHGEN_RECORD * (b1 - b0)), all(BHGEN_RECORD * nb);
    if (int e = bhgen_generate_local(d, lo, hi, buf, own.data(), nthreads)) return e;

    int count = int(b1 - b0);
    std::vector<int> counts(size), displs(size, 0);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int i = 1; i < size; ++i) displs[i] = displs[i - 1] + counts[i - 1];
    if (uint64_t(displs[size - 1]) + uint64_t(counts[size - 1]) != nb) return 3;  // cannot happen if ranges tile
    MPI_Datatype MOM;
    MPI_Type_contiguous(BHGEN_RECORD, MPI_DOUBLE, &MOM);
    MPI_Type_commit(&MOM);
    MPI_Allgatherv(own.data(), count, MOM, all.data(), counts.data(), displs.data(), MOM, comm);
    MPI_Type_free(&MOM);
    return hash ? bhgen_finalize_checksum(d, all.data(), lo, hi, buf, nthreads, hash)
                : bhgen_finalize(d, all.data(), lo, hi, buf, nthreads);
}

static uint64_t sum_ranks(uint64_t h, MPI_Comm comm) {
    uint64_t all = 0;
    MPI_Allreduce(&h, &all, 1, MPI_UINT64_T, MPI_SUM, comm);
    return all;
}

// h: checksum of the whole data set. Same answer on every rank, only rank 0 prints.
static int compare(const bhgen_dataset* d, MPI_Comm comm, uint64_t h) {
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) return bhgen_check(d, h);
    int has = 0;
    const uint64_t want = bhgen_expected_checksum(d, &has);
    return !has ? -1 : (h == want ? 0 : 1);
}

extern "C" {

int bhgen_mpi_generate(const bhgen_dataset* d, MPI_Comm comm, uint64_t lo, uint64_t hi, double* buf, int nthreads) {
    return generate(d, comm, lo, hi, buf, nthreads, nullptr);
}

int bhgen_mpi_generate_verify(const bhgen_dataset* d, MPI_Comm comm, uint64_t lo, uint64_t hi, double* buf, int nthreads,
                              uint64_t* checksum, int* verified) {
    uint64_t h = 0;
    if (int e = generate(d, comm, lo, hi, buf, nthreads, &h)) return e;
    h = sum_ranks(h, comm);
    if (checksum) *checksum = h;
    *verified = compare(d, comm, h);
    return 0;
}

int bhgen_mpi_generate_verify_f(const bhgen_dataset* d, MPI_Fint comm, uint64_t lo, uint64_t hi, double* buf, int nthreads,
                                uint64_t* checksum, int* verified) {
    return bhgen_mpi_generate_verify(d, MPI_Comm_f2c(comm), lo, hi, buf, nthreads, checksum, verified);
}

int bhgen_mpi_generate_f(const bhgen_dataset* d, MPI_Fint comm, uint64_t lo, uint64_t hi, double* buf, int nthreads) {
    return bhgen_mpi_generate(d, MPI_Comm_f2c(comm), lo, hi, buf, nthreads);
}

uint64_t bhgen_mpi_checksum(const double* buf, uint64_t lo, uint64_t hi, MPI_Comm comm, int nthreads) {
    return sum_ranks(bhgen_checksum(buf, lo, hi, nthreads), comm);
}

uint64_t bhgen_mpi_checksum_f(const double* buf, uint64_t lo, uint64_t hi, MPI_Fint comm, int nthreads) {
    return bhgen_mpi_checksum(buf, lo, hi, MPI_Comm_f2c(comm), nthreads);
}

int bhgen_mpi_verify(const bhgen_dataset* d, MPI_Comm comm, const double* buf, uint64_t lo, uint64_t hi, int nthreads,
                     uint64_t* checksum) {
    const uint64_t h = bhgen_mpi_checksum(buf, lo, hi, comm, nthreads);
    if (checksum) *checksum = h;
    return compare(d, comm, h);
}

int bhgen_mpi_verify_f(const bhgen_dataset* d, MPI_Fint comm, const double* buf, uint64_t lo, uint64_t hi, int nthreads,
                       uint64_t* checksum) {
    return bhgen_mpi_verify(d, MPI_Comm_f2c(comm), buf, lo, hi, nthreads, checksum);
}

}  // extern "C"
