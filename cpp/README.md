# bhgen – parallel, reproducible generator (libbhgen 2.4.0)

Status: libbhgen 2.4.0 (24.12.2026), header and C library (C, Fortran, Julia, MPI). Generates Plummer systems, the
Three Disk states at 4 and 5 Myr and simple scenarios; the disc generator (`generate_data.py`) is not ported.
The benchmark inputs are in [`../datasets`](../datasets/README.md).

## Changelog
**2.4.0 (2026-12-24)** – faster, no byte and no format changes (150k to 64M Plummer, Three Disk 1M to 64M compared with 2.3).
- Philox: the rounds that all draws of a body share are computed once, 2 (AVX2) or 4 (AVX-512) blocks side by side,
  conversion to `double` without multiplications. The checksum uses the 64-bit vector multiply on Zen 4/5 only
  (on Cascade Lake it is slower than the 32-bit products).
- `bhgen_finalize_checksum`: correction and checksum in one pass over the memory instead of two.
- `bhgen_prefer_large_pages(buf, bytes)`: 2 MB pages for a large, not yet written buffer (Linux with transparent huge
  pages `madvise` or `always`). Optional; the library never changes the pages of a buffer on its own.
- `bhgen_mpi_generate_verify`: `bhgen_mpi_generate` and `bhgen_mpi_verify` in one call, with the one-pass checksum.
- All three have Fortran interfaces.

**2.3.0 (2026-12-22)** – no byte of an
existing data set changes (150k, 1M, 8M, 64M and 512M Plummer, Three Disk 43,200 and 1,000,001 bodies compared with 2.2).
- Batched sampling (`bhgen_batch.hpp`), 64 bodies at a time, with AVX-512, AVX2, SSE2 and scalar paths that give the
  same bytes. Three Disk selects its cell with a lookup table instead of a binary search.
- `bhgen_tool X.sys annotate OUT.sys` writes the checksum and, for Plummer files, one `correction` line per system.
  With these lines a rank needs neither the Allgather nor `finalize`. Files without them work as before.
  **Older libraries reject annotated files** (unknown tag), so distribute them only after all codes have 2.3.
- `bhgen_generate_ids(d, ids, n, step, out, nthreads)`: final states of any ids in any order, no communication.
- New format `bhgen-scenario-1` (`bhgen_scenario.hpp`): `ball`, `dehnen`, `box` (rotated slab) and `point` components, optionally moving
  along `site` lines with `schedule LEG DWELL`. `bhgen_generate_step` gives a range at any step. The checksum belongs
  to step 0. Positions are prescribed; the states are not evolved and not in equilibrium.
- The Fortran and Julia modules have no wrappers for the two new functions yet.
- Inside a task runtime call with `nthreads = 1` from the runtime's own tasks. In HPX on argon-tesla, the default
  (OpenMP) took 74-87 ms per step for 250k bodies per rank, HPX tasks of 4096 bodies 22-27 ms (both with barrier).

**2.1.0 (2026-12-03)** – no byte of any data set changes: self-test golden `0x9695a42a47eaff03` and all published
checksums are the same (verified on argon-tesla, Slurm jobs 1315/1316).
- `.sys` header lines `format bhgen-plummer-2`, `n <N>`, `checksum <16 hex>`. `format` names the generator
  (the bytes), independent of the library version; an unknown format is an error. Files of 2.0 without these lines
  are still read; verifying them gives a warning. libbhgen 2.0 ignores the new lines (it skipped unknown tags; tested
  with the 2.0 build: same checksum).
- Strict parsing: unknown tags, malformed numbers (`strtod` end pointer), missing or extra tokens, repeated header
  lines, flags other than 0/1, an `n` that does not match the systems, non-consecutive systems → error with file and
  line. Numbers are parsed in the "C" locale (`strtod_l`), so a host's `setlocale` (decimal comma) cannot change them.
- New API: `bhgen_version()`, `BHGEN_VERSION_*`, `bhgen_format()`, `bhgen_expected_checksum(d, &has)`,
  `bhgen_check(d, checksum)` (0 match, 1 mismatch, −1 none declared; prints), `bhgen_mpi_verify(d, comm, buf, lo, hi,
  nthreads, &checksum)` (collective, same answer on every rank) and `bhgen_mpi_verify_f`; Fortran (`bhgen_check`,
  `bhgen_mpi_verify`, `bhgen_format`, `bhgen_expected_checksum`, `bhgen_version`) and Julia (`BHGen.check`, …).
- Every code calls the check after generating and stops on a mismatch (PEPC, FaPra, Charm++, HPX, PaRSEC, TTG,
  ItoyoriFBC, Julia/Dagger).
- `bhgen_tool X.sys checksum` (bounded memory, 2 generations in 4M-body chunks) and `info`; `--version`;
  `make tools`, `make install PREFIX=dir` (flat directory as the codes expect it).
- `plummer_systems.py` writes `format`, `n` and `checksum` (computed with `bhgen_tool`, or `--checksum HEX`);
  `--stamp X.sys` adds the lines to an existing file in place. **The md5 of a stamped `.sys` changes** (the
  systems lines stay byte-identical), so md5 values of the old files no longer apply.
- Tests: `make test` adds `tests/test_parse.c` (17 malformed files, legacy/2.1 files, check results, de_DE locale),
  `tests/two_v21.sys`, and `tests/two_wrong.sys` (wrong declared checksum, must fail in C and Fortran).

**2.0 (2026-12-01)** – v2 sampler (only `+ - * /` and `sqrt`), library with fixed flags, MPI layer; the state the codes
were integrated with.

## Data sets and checksums (stamped 03.12.2026)
All from `examples/plummer_two_galaxies.json` (`--total N`), checksum declared in the file:

| N | checksum | N | checksum |
|---|---|---|---|
| 100,000 | `732bd5ac74d9fc7e` | 4,000,000 | `5251461f1f5f51e9` |
| 256,000 | `478801527f6e0ca7` | 8,000,000 | `c376df40a62f0b69` |
| 512,000 | `72bf01cf8f0f73c6` | 16,000,000 | `c79d38b1d469adf8` |
| 1,000,000 | `b7136b175b0383f2` | 64,000,000 | `e9a228137b0faa5b` |
| 2,000,000 | `9133ad300bbdb39d` | 512,000,000 | `e3414a5ff3c4c59f` |
| `tests/two.sys` (150,000) | `846c790bf295111b` | | |

## Reproducibility contract
- Body i depends only on `(seed, global id i)`. Its random numbers come from
  Philox4x32-10 (key = seed, counter = (id, draw block, stream tag)), so any
  process can generate any id range on its own.
- The sampler uses only `+ - * /` and `sqrt`. IEEE 754 rounds them exactly, so no libm is
  needed.
  - **Verified** on x86 only: Lunar Lake, Skylake-SP, Cascade Lake, Zen 1 and Xeon Phi KNL,
    with GCC 13.3 and 15.2 and clang 21.
  - **Expected** on any IEEE-754 platform with these flags. ARM was not tested.
  - Radius: the maximum of three uniforms has CDF t³. Then r = a·t/√(1−t²),
    which inverts M(r)/M = r³/(r²+a²)^{3/2}.
  - Directions: Marsaglia (1972).
  - Speed: von-Neumann rejection on q²(1−q²)^{7/2}, with (1−q²)^{7/2} written as w³√w.
- Build with `-ffp-contract=off` and without `-ffast-math`. These alter the bytes:
  - an FMA build: GCC `-march=native` contracts by default, and clang 14+ defaults to `-ffp-contract=on`;
  - fast-math: HPX uses it (#37), and Intel icx defaults to a fast FP model.
- **Guards:**
  - The header refuses `-ffast-math` (`#error`).
  - `bhgen::selftest()` generates a built-in data set (70,000 bodies, two systems, a block
    crossing a split) and compares it with a golden checksum (`0x9695a42a47eaff03`).
    Every code that includes the header should call it at start-up and abort on failure;
    both drivers do.
  - Verified: the selftest passes with `-ffp-contract=off` (GCC `-O0`/`-O2`/`-O3`, clang,
    argon-tesla/epyc/knl). It fails with GCC `-O3 -march=native` (`b9d3e04e…`) and with
    clang's default contraction (`e71f3a3f…`).
- **The dataset file (`.sys`) is the canonical artifact, not the JSON.**
  `plummer_systems.py` resolves orbits with Python's `math.cos`/`sin`, so regenerating it
  elsewhere can change the last bits. Distribute the `.sys` file (since 2.1 it carries its
  expected checksum, e.g. `e3414a5ff3c4c59f` for `p512000000.sys`, and the codes compare
  against it automatically), and do not regenerate it per site.
- The centre-of-mass and momentum correction of a system is a global sum, defined
  as follows:
  - The ids are cut into fixed blocks of 65,536 (`BLOCK`). Each block is summed in id order.
  - The block sums are added in block order.
  - A block belongs to the process that holds its first id. That process sums the
    block from its buffer and generates the ids past its own range itself.
  - The block moments (7 doubles per block, about 440 KB for 512M bodies) are
    all-gathered in rank order, which is block order.
- The data set is defined by the dataset file plus this header. The dataset file
  holds G, seed and the systems with orbits already resolved, as hex floats.
- This is a new sample. It does not match `generate_plummer_data.py` bit for bit,
  but it is the same Plummer model.

## Library libbhgen (recommended way for the team codes)
`make` builds `libbhgen.a/.so` and, if `mpicxx` is found, `libbhgen_mpi.a/.so`.
- **Fixed flags:** the Makefile pins `-O3 -ffp-contract=off -fno-fast-math
  -fno-math-errno`; only `ARCH` (default `-march=native`) can be changed. The flags of
  the calling code therefore cannot change the bytes. The library calls no libm function.
- **Interfaces:**

  | language | interface |
  |---|---|
  | C, C++ | `bhgen.h`; with MPI also `bhgen_mpi.h` |
  | Fortran | module `bhgen.f90` (`iso_c_binding`) |
  | Julia | `bhgen.jl` (`ccall`) |
- **Linking:** link with `-lstdc++ -lm -fopenmp` (static) or against the `.so`.

```c
#include "bhgen_mpi.h"
if (!bhgen_selftest()) MPI_Abort(comm, 1);               /* call at start-up */
bhgen_dataset *d = bhgen_open("plummer.sys");
uint64_t n = bhgen_total(d), lo = n * rank / size, hi = n * (rank + 1) / size;
double *buf = malloc(7 * (hi - lo) * sizeof(double));    /* x,y,z,vx,vy,vz,m per body */
bhgen_mpi_generate(d, comm, lo, hi, buf, 0);             /* collective; 0 = OpenMP default threads */
uint64_t h;                                              /* compare with the .sys checksum (2.1) */
if (bhgen_mpi_verify(d, comm, buf, lo, hi, 0, &h) > 0) MPI_Abort(comm, 4);
/* or both in one call, faster: */
if (bhgen_mpi_generate_verify(d, comm, lo, hi, buf, 0, &h, &verified) || verified > 0) MPI_Abort(comm, 4);
```
- **Ranges:** any ranges that tile `[0, n)` in rank order; a rank may have an empty range.
  A bad tiling returns 2 on every rank.
- **Fortran:** `bhgen_mpi_generate(d, MPI_COMM_WORLD, lo, hi, buf, 0)` with `use mpi`
  (with `mpi_f08`: `comm%MPI_VAL`).
- **Task runtimes:**
  - `nthreads = 1` makes a call serial. It then fits a 64 KB stack (HPX default), which `make test` checks.
  - A rank's range can be cut into consecutive chunks that separate tasks pass to
    `bhgen_generate_local`. Their owned blocks, concatenated in chunk order, are those of
    the whole range (tested, see `tests/test_c.c` (b)).
  - `bhgen_generate_serial` produces any sub-range in one process. It also computes all
    block moments, which costs a full extra generation.

## One pass per process (header API)
```cpp
bhgen::Dataset d = bhgen::read_dataset("plummer.sys");
auto [b0, b1] = bhgen::owned_blocks(d, lo, hi);         // blocks whose first id is in [lo,hi)
std::vector<double> buf(7 * (hi - lo));                   // x,y,z,vx,vy,vz,m (PEPC order)
std::vector<bhgen::Moments> mine(b1 - b0), all(d.blocks);
bhgen::generate_local(d, lo, hi, buf.data(), mine.data());   // OpenMP inside
MPI_Allgatherv(mine -> all, in rank order, 7 doubles per block);
bhgen::finalize(d, all.data(), lo, hi, buf.data());         // correction in place
```
`std::vector` writes zeros first. For large ranges use `std::unique_ptr<double[]>(new double[n])`, call
`bhgen::prefer_large_pages` on it before `generate_local`, and `bhgen::finalize_checksum` instead of `finalize` and
`checksum`.
Global id of `buf[7*k]` is `lo + k`. A rank's range can have any size, and ranges
must be in rank order. `bhgen::checksum(buf, lo, hi)` adds per-body hashes; summed
over the ranks (MPI_SUM), the result does not depend on the partition.

## Files
| file | purpose |
|---|---|
| `bhgen.hpp` | header-only C++17 generator |
| `bhgen_mpi.cpp` | MPI driver: even or `--uneven` split, Allgatherv, optional shared output with `MPI_File_write_at_all`, phase times, checksum |
| `bhgen_tool.cpp` | single-process driver: `write OUT.bin [--parts P]` (emulates P ranks), `bench` |
| `plummer_systems.py` | JSON config (`generate_plummer_data.py` format) → dataset file; `--total N` rescales the counts |
| `plummer_ref.py` | slow pure-Python reference of the same spec; `kat` (Philox known-answer tests), `stats` |
| `bhgen.h`, `bhgen_c.cpp` | C ABI of the library |
| `bhgen_mpi.h`, `bhgen_mpi_c.cpp` | MPI layer: `bhgen_mpi_generate`, `bhgen_mpi_verify`, `bhgen_mpi_generate_verify`, `bhgen_mpi_checksum`, plus `_f` variants for Fortran handles |
| `bhgen.f90` | Fortran module |
| `bhgen.jl` | Julia module (`ccall`); `mpi_generate!` exchanges the block moments through MPI.jl |
| `Makefile` | library with fixed flags; tests |
| `tests/` | `test_c.c`, `test_f.f90`, `test_mpi.c`, `test_mpi_f.f90`, `test_parse.c` (all built with `-ffast-math` on purpose), `two.sys` (150k, 2.0 file), `two_v21.sys`, `two_wrong.sys`, `test_scenario.cpp` |

## Checks on the laptop (Core Ultra 7 258V, 2026-12-01)
- Philox KAT passes (Random123 vectors).
- 150,000 bodies (`plummer_two_galaxies.json`, 3 blocks in the primary system). These all
  produce the same bytes (md5 `2a26098f…`, checksum `846c790bf295111b`):
  - GCC 15.2 at `-O3 -march=native`, with 1/3/7 emulated ranks (uneven) and 1/8 threads
  - GCC 15.2 at `-O0`
  - clang 21.1 at `-O3 -march=native`
  - the Python reference

  The FMA build differs, as expected.
- Statistics:
  - 1M bodies, one sphere with no cutoff: radial KS 0.00107 (95 % threshold 0.00136),
    KS of q = v/v_esc against q²(1−q²)^{7/2} 0.00058.
  - Directions are isotropic: ⟨z²⟩ = 0.3339, ⟨v_r²⟩/⟨v²⟩ = 0.3337.
  - 20,000 bodies, three seeds: 2T/|U| 0.984–0.990, the same as the old generator (0.991–0.999).

## MPI on argon (2026-12-01, Slurm jobs 1154–1156, Open MPI 4.1.6, GCC 13.3, `-O3 -march=native -ffp-contract=off`, built per node type)
**Reproducibility: every run gives the same bytes.** The machines span four x86
generations, from AVX2 to AVX-512 and Xeon Phi.

| machine | layouts | 150k checksum / md5 of written file | 64M checksum | 512M checksum |
|---|---|---|---|---|
| laptop, Core Ultra 7 258V | 1/3/7 emulated ranks, 1/8 threads | `846c790bf295111b` / `2a26098f…` | – | – |
| argon-tesla[1-2], 2 × Xeon Silver 4116, **2 nodes** | 2×24, 8×6 (uneven), 48×1 (uneven) | same / same (MPI-IO) | `e9a228137b0faa5b` (2×24, 48×1 uneven) | `e3414a5ff3c4c59f` (2×24, 8×6) |
| argon-epyc, EPYC 7551P | 1×32, 4×8 (uneven), 32×1 (uneven) | same / same | same (1×32, 32×1 uneven) | same (1×32, 4×8) |
| argon-knl, Xeon Phi 7210 | 1×64, 4×16 (uneven), 64×1 (uneven) | same / same | same (1×64, 64×1 uneven) | – |

**Times** (best of 2, max over ranks, no I/O):

| machine | bodies | layout | generate | allgather | finalize | total |
|---|---|---|---|---|---|---|
| 2 × argon-tesla (48 cores) | 512M | 8×6 | 2.91 s | 0.12 s | 0.25 s | **3.28 s** |
| 2 × argon-tesla | 512M | 2×24 | 3.57 s | 0.26 s | 0.35 s | 4.18 s |
| argon-epyc (32 cores) | 512M | 4×8 | 3.97 s | 0.07 s | 0.51 s | 4.55 s |
| argon-epyc | 512M | 1×32 | 5.17 s | – | 1.33 s | 6.50 s |
| argon-knl (64 cores) | 64M | 1×64 | 1.02 s | – | 0.02 s | 1.04 s |
| pcsgs04, i9-10980XE, 1 thread | 8M | – | 0.96 s (**120 ns/body**) | – | 0.05 s | 1.01 s |
| pcsgs04, 36 threads | 512M | – | 3.64 s | – | 1.14 s | 4.78 s |

- v2 is 3.1× faster than v1 on one core (120 against 375 ns/body). v1 used libm and two passes.
- The "allgather" time of the uneven runs is mostly waiting: the slowest rank of a
  deliberately uneven split.
- `finalize` is a memory-bound pass over the buffer. In one process with many threads it is
  slow because the buffer is first touched by the master thread (NUMA). Several ranks per
  node, or a parallel first touch, help.
- Writing over NFS (home) with MPI-IO is slow (150k bodies: 0.02–62 s depending on the
  rank count). This only tests correctness, it is not a measurement of the file system.

## Estimate for the benchmark machines (not measured there)
About 0.12–0.27 µs per body and core. On one Otus node (192 cores), 512M bodies take
about 0.3–0.7 s, and about 0.05–0.1 s on 8 nodes. Team measurements of input reading (#15):
CSV with rank 0 and scatter 757–834 s; ItoyoriFBC parallel CSV 11.8 s (1 node) and 2.8 s
(8 nodes). Reading 27 GiB of binary data needs a file system rate of 27–270 GB/s to match.

## v1 (superseded)
v1 followed `generate_plummer_data.py` with `pow`, `sin` and `cos` and two passes: 0.37 µs/body
on pcsgs04, 512M in 9.4 s with 36 threads. Laptop and pcsgs04 gave equal bytes, but that
depended on libm.

## Library tests (2026-12-01)
All test programs are compiled and linked with `-O3 -march=native -ffast-math`, i.e. the
hostile flags of a calling code.
- **Laptop:** C and Fortran (single process), C/MPI with 3 uneven ranks, Fortran/MPI with
  4 ranks: checksum `846c790bf295111b`. Chunked calls (3 ranks × 7 chunks, `nthreads = 1`)
  and a sub-range alone are byte-identical to the full serial result.
- **argon** (Slurm jobs 1166–1168, Open MPI 4.1.6, GCC 13.3):

  | machine | C | Fortran | C/MPI | Fortran/MPI |
  |---|---|---|---|---|
  | 2 × argon-tesla (2 nodes) | ok | ok | 2 and 48 ranks (150k), 2 (64M), 8 (512M) | 48 (150k), 8 (64M) |
  | argon-epyc | ok | ok | 1 and 32 (150k), 1 (64M), 4 (512M) | 32 (150k), 4 (64M) |
  | argon-knl | ok | ok | 1 and 64 (150k), 1 (64M), 4 (512M) | 64 (150k), 4 (64M) |

  - Every run gives the expected checksum: 150k `846c790bf295111b`, 64M
    `e9a228137b0faa5b`, 512M `e3414a5ff3c4c59f`.
  - The self-test passes everywhere.
  - A deliberately broken tiling returns 2 on every rank. In runs with one rank the
    test's "broken" tiling is valid, so rc 0 is correct there.
  - Time for 512M via `bhgen_mpi_generate`: 2 tesla nodes 3.4 s, epyc 4.8 s, KNL 9.9 s.
- **Julia:** `bhgen.jl`, including `mpi_generate!`, tested on two nodes with Julia 1.12.7 (24.12.2026).

## Integration into the team codes
- Use the library (above), not the header. The library is built with its own fixed flags,
  so it also works for HPX with `-ffast-math`, for PaRSEC (C), Julia and PEPC (Fortran).
- OpenMP inside the library may clash with AMT thread pools (HPX, Charm++, PaRSEC). Pass
  `nthreads = 1` and split the range into chunks for the runtime's own tasks.
- `libbhgen_mpi` must be built with the same MPI the code uses. Open MPI's and MPICH's
  C++ bindings are switched off (`OMPI_SKIP_MPICXX`), so only the C MPI library is needed.

## Limits
- Snapshots of an evolved state (restart points, SC meeting 19.11., #36) cannot be
  generated; they need a file.
- Only the Plummer generator is ported. The disc generator would port the same way
  (it has no global correction).
- `MPI_File_write_at_all` writes in pieces of 1 GiB per call (the int count limit).

## Three Disk at 4 and 5 Myr (libbhgen 2.2)

`models/4myr-43200.sys` and `models/5myr-43200.sys` use the
`bhgen-three-disk-1` format. A descriptor contains `format`, `n`,
`G`, `seed`, `model`, and the usual `checksum` when verified.
The model path is relative to the descriptor. Copy both files together.
Use `bhgen_tool X.sys info` to inspect the metadata and
`bhgen_tool X.sys write particles.bin` to export PEPC-order doubles.
After changing N or the seed, discard the old checksum, compute the
new value with `bhgen_tool X.sys checksum`, and record it in the
descriptor before distributing the input.

The C, C++, MPI, Fortran and Julia interfaces remain the same.
`bhgen_format()` returns `BHGEN_THREE_DISK_FORMAT` (3). These inputs
have zero correction blocks. Generation already preserves each
population's physical mass and the three fixed central objects.
The generator samples the fitted local six-dimensional mixtures using
the library's Philox stream and a fixed clipped normal-quantile table,
with arithmetic compiled under the existing strict FP flags. The
coefficients correspond to the earlier statistical Three Disk models.
The draws are a new deterministic realization of those models.

A binary sidecar begins with `BH3D0001` and epoch (u32). Each of the
three populations contains its fitted star count and cell count (u32),
stellar mass and relative mass amplitude (f64), and the fixed seven
central-object fields in PEPC order. Each cell has a cumulative archive
count (u32), six joint position/velocity means and a row-major 6×6
covariance factor (f64). Numeric fields are little endian. Invalid
epochs, masses, non-finite coefficients, unordered weights and trailing
or truncated bytes are rejected. The old Plummer format preserves its original
checksum and verification behavior.
