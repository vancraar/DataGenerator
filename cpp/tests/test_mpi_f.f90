! MPI test of libbhgen from Fortran (use mpi, integer communicator)
program test_mpi_f
  use, intrinsic :: iso_c_binding
  use mpi
  use bhgen
  implicit none
  type(c_ptr) :: d
  integer :: ierr, rank, nranks, v
  integer(c_int64_t) :: n, lo, hi, h
  real(c_double), allocatable :: buf(:, :)
  character(len=512) :: path
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nranks, ierr)
  call get_command_argument(1, path)
  if (bhgen_selftest() /= 1) call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
  d = bhgen_open(path)
  n = bhgen_total(d)
  lo = n * rank / nranks
  hi = n * (rank + 1) / nranks
  allocate(buf(7, max(hi - lo, 1_c_int64_t)))
  if (bhgen_mpi_generate(d, MPI_COMM_WORLD, lo, hi, buf, 0) /= 0) call MPI_Abort(MPI_COMM_WORLD, 2, ierr)
  v = bhgen_mpi_verify(d, MPI_COMM_WORLD, buf, lo, hi, 0, h)
  if (rank == 0) write(*, '(a, i0, a, z16.16, a, i0)') "Fortran/MPI: ", nranks, " ranks, checksum ", h, ", verify ", v
  if (v > 0) call MPI_Abort(MPI_COMM_WORLD, 4, ierr)
  call bhgen_close(d)
  call MPI_Finalize(ierr)
end program
