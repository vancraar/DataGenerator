/* bhgen.h - C interface of the reproducible Plummer generator (libbhgen 2.4.0)
 *
 * Link with libbhgen (built by the Makefile with its own fixed flags, so the
 * flags of the calling code - -ffast-math, FMA contraction - cannot change the
 * results). Usable from C, C++, Fortran (bhgen.f90) and Julia (bhgen.jl).
 *
 * Data layout: 7 doubles per body in PEPC order x, y, z, vx, vy, vz, m.
 * buf[7*k] belongs to global id lo + k. Moments: 7 doubles per block.
 *
 * One pass per process (rank r holds ids [lo, hi), ranges in rank order):
 *   bhgen_dataset *d = bhgen_open("plummer.sys");
 *   bhgen_owned_blocks(d, lo, hi, &b0, &b1);
 *   bhgen_generate_local(d, lo, hi, buf, mine, nthreads);   mine: 7*(b1-b0) doubles
 *   MPI_Allgatherv(mine -> all, in rank order);             all: 7*bhgen_num_blocks(d)
 *   bhgen_finalize(d, all, lo, hi, buf, nthreads);
 * or, with MPI, simply bhgen_mpi_generate() from bhgen_mpi.h.
 * Then check the result against the checksum the data set file declares:
 *   if (bhgen_check(d, checksum_of_all_ranks) > 0) abort();   (one rank)
 * or bhgen_mpi_verify() (collective). Every code must do this and stop on a mismatch.
 *
 * Inside a task runtime a rank's range may be cut into consecutive chunks that
 * are processed by separate tasks with nthreads = 1: the owned blocks of the
 * chunks are disjoint and, concatenated in chunk order, equal the owned blocks
 * of the whole range. The same holds for bhgen_finalize on chunks.
 *
 * nthreads: 0 = OpenMP default, 1 = serial, n = n threads. Results never depend on it.
 * Functions returning int return 0 on success.
 */
#ifndef BHGEN_H
#define BHGEN_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BHGEN_RECORD 7
#define BHGEN_VERSION_MAJOR 2
#define BHGEN_VERSION_MINOR 4
#define BHGEN_VERSION_PATCH 0
#define BHGEN_FORMAT 2   /* generator format "bhgen-plummer-2" (defines the bytes) */
#define BHGEN_THREE_DISK_FORMAT 3   /* generator format "bhgen-three-disk-1" */
#define BHGEN_SCENARIO_FORMAT 4     /* generator format "bhgen-scenario-1" */

typedef struct bhgen_dataset bhgen_dataset;

/* 1 if this build reproduces the reference bytes, 0 otherwise. Call at start-up. */
int bhgen_selftest(void);
/* golden and actual self-test checksums, for error messages */
uint64_t bhgen_selftest_checksum(void);
uint64_t bhgen_selftest_golden(void);

/* version of the linked library, e.g. "2.4.0" (compare with BHGEN_VERSION_* of the header) */
const char* bhgen_version(void);

/* Reads a data set file (.sys). Strict: an unknown tag, a malformed number, extra tokens or an
   'n' line that does not match the systems is an error. NULL on error (message on stderr). */
bhgen_dataset* bhgen_open(const char* path);
void bhgen_close(bhgen_dataset* d);

uint64_t bhgen_total(const bhgen_dataset* d);       /* number of bodies */
uint64_t bhgen_num_blocks(const bhgen_dataset* d);  /* number of reduction blocks; 0 if generate_local
   already returns final states (Three Disk, scenarios, Plummer files with 'correction' lines) */
double bhgen_G(const bhgen_dataset* d);              /* gravitational constant of the data set */
/* BHGEN_FORMAT, BHGEN_THREE_DISK_FORMAT, BHGEN_SCENARIO_FORMAT, or 0 for a legacy file without a format line. */
int bhgen_format(const bhgen_dataset* d);

/* checksum the file declares ('checksum' line); *has = 1 if present, 0 if not (*has may be NULL) */
uint64_t bhgen_expected_checksum(const bhgen_dataset* d, int* has);

/* Compare the checksum of the WHOLE data set (sum over all ranks, see bhgen_checksum) with the
   declared one. Returns 0 if equal; 1 if different (error message on stderr); -1 if the file
   declares no checksum (warning on stderr: older file, cannot verify). Callers stop on > 0.
   Prints, so call it on one rank only (or use bhgen_mpi_verify). */
int bhgen_check(const bhgen_dataset* d, uint64_t checksum);

/* blocks owned by ids [lo, hi): [*b0, *b1) */
void bhgen_owned_blocks(const bhgen_dataset* d, uint64_t lo, uint64_t hi, uint64_t* b0, uint64_t* b1);

/* phase 1: uncorrected states of [lo, hi) into buf (7*(hi-lo) doubles) and the
   moments of the owned blocks into moments (7*(b1-b0) doubles) */
int bhgen_generate_local(const bhgen_dataset* d, uint64_t lo, uint64_t hi, double* buf, double* moments, int nthreads);

/* phase 2: all block moments (7*num_blocks doubles, block order) -> correction in place */
int bhgen_finalize(const bhgen_dataset* d, const double* all_moments, uint64_t lo, uint64_t hi, double* buf, int nthreads);

/* bhgen_finalize and bhgen_checksum in one pass over the memory (since 2.4; also for data sets with
   0 blocks). Same states and same checksum as the two calls. */
int bhgen_finalize_checksum(const bhgen_dataset* d, const double* all_moments, uint64_t lo, uint64_t hi, double* buf,
                            int nthreads, uint64_t* checksum);

/* Optional, since 2.4: back a large buffer with 2 MB pages (Linux; elsewhere it does nothing). Call it
   after the allocation and before the first write. Changes no result, only the cost of page faults. */
void bhgen_prefer_large_pages(void* buf, size_t bytes);

/* On-the-fly access, no communication and no other body needed. Final states of the bodies
   ids[0..n), any order, 7 doubles each, at a step of the scenario schedule (step 0 = the data set).
   A replay calls this for the bodies a rank owns at the moment. Returns 1 for an id outside the data
   set, for step > 0 outside scenarios, and for Plummer files without 'correction' lines. */
int bhgen_generate_ids(const bhgen_dataset* d, const uint64_t* ids, uint64_t n, uint64_t step, double* out, int nthreads);
/* the same for the range [lo, hi) of a scenario (faster than ids) */
int bhgen_generate_step(const bhgen_dataset* d, uint64_t step, uint64_t lo, uint64_t hi, double* buf, int nthreads);

/* partition-independent checksum of [lo, hi); add the values of all ranks (mod 2^64) */
uint64_t bhgen_checksum(const double* buf, uint64_t lo, uint64_t hi, int nthreads);

/* the moments of all blocks (7*num_blocks doubles, block order) computed in this process; with
   them any range can be produced independently: bhgen_generate_local(lo, hi, buf, scratch, ...)
   followed by bhgen_finalize(all_moments, lo, hi, buf, ...). Costs one generation of the whole
   data set. */
int bhgen_all_moments(const bhgen_dataset* d, double* all_moments, int nthreads);

/* single process: the whole range [lo, hi) of a data set in one call (computes
   all block moments itself; costs extra work if [lo, hi) is not everything) */
int bhgen_generate_serial(const bhgen_dataset* d, uint64_t lo, uint64_t hi, double* buf, int nthreads);

#ifdef __cplusplus
}
#endif
#endif
