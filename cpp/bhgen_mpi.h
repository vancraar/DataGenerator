/* bhgen_mpi.h - MPI convenience layer of libbhgen (library libbhgen_mpi)
 *
 * Every rank of comm passes its own id range [lo, hi). The ranges must be
 * consecutive in rank order and together cover [0, bhgen_total(d)); a rank may
 * have an empty range. Collective; returns 0 on success, 2 if the ranges do not
 * tile the data set (on every rank).
 */
#ifndef BHGEN_MPI_H
#define BHGEN_MPI_H
#include <mpi.h>
#include "bhgen.h"

#ifdef __cplusplus
extern "C" {
#endif

int bhgen_mpi_generate(const bhgen_dataset* d, MPI_Comm comm, uint64_t lo, uint64_t hi, double* buf, int nthreads);
/* same with a Fortran communicator handle (Fortran: comm%MPI_VAL or integer comm; Julia: comm.val) */
int bhgen_mpi_generate_f(const bhgen_dataset* d, MPI_Fint comm, uint64_t lo, uint64_t hi, double* buf, int nthreads);

/* bhgen_mpi_generate and bhgen_mpi_verify in one call (since 2.4): the checksum is computed in the pass of
   the correction, not in a second one. Returns the error code of the generation (0 ok); *verified receives
   the answer of bhgen_mpi_verify (0 match, 1 mismatch, -1 no declared checksum), *checksum (may be NULL) the
   checksum of the whole data set, both the same on every rank. Callers stop on *verified > 0. */
int bhgen_mpi_generate_verify(const bhgen_dataset* d, MPI_Comm comm, uint64_t lo, uint64_t hi, double* buf, int nthreads,
                              uint64_t* checksum, int* verified);
int bhgen_mpi_generate_verify_f(const bhgen_dataset* d, MPI_Fint comm, uint64_t lo, uint64_t hi, double* buf, int nthreads,
                                uint64_t* checksum, int* verified);

/* checksum of the whole data set (sum over ranks), returned on every rank */
uint64_t bhgen_mpi_checksum(const double* buf, uint64_t lo, uint64_t hi, MPI_Comm comm, int nthreads);
uint64_t bhgen_mpi_checksum_f(const double* buf, uint64_t lo, uint64_t hi, MPI_Fint comm, int nthreads);

/* Collective: checksum of the whole data set (as bhgen_mpi_checksum) compared with the value the
   data set file declares. Same return value on every rank as bhgen_check (0 match, 1 mismatch,
   -1 no declared checksum); rank 0 of comm prints the message. *checksum (may be NULL) receives
   the computed value. Callers stop on > 0, e.g. if (bhgen_mpi_verify(...) > 0) MPI_Abort(comm, 1). */
int bhgen_mpi_verify(const bhgen_dataset* d, MPI_Comm comm, const double* buf, uint64_t lo, uint64_t hi, int nthreads,
                     uint64_t* checksum);
int bhgen_mpi_verify_f(const bhgen_dataset* d, MPI_Fint comm, const double* buf, uint64_t lo, uint64_t hi, int nthreads,
                       uint64_t* checksum);

#ifdef __cplusplus
}
#endif
#endif
