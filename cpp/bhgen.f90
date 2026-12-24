! bhgen.f90 - Fortran interface to libbhgen 2.4 (iso_c_binding)
!
! Ids are 0-based and passed as integer(c_int64_t); buf(7, hi-lo) holds
! x,y,z,vx,vy,vz,m per body, buf(:, k) is global id lo + k - 1.
module bhgen
  use, intrinsic :: iso_c_binding
  implicit none
  private
  public :: bhgen_selftest, bhgen_selftest_checksum, bhgen_selftest_golden, bhgen_open, bhgen_close, &
            bhgen_total, bhgen_num_blocks, bhgen_G, bhgen_owned_blocks, bhgen_generate_local, &
            bhgen_finalize, bhgen_checksum, bhgen_generate_serial, bhgen_mpi_generate, bhgen_mpi_checksum, &
            bhgen_format, bhgen_expected_checksum, bhgen_check, bhgen_mpi_verify, bhgen_version, &
            bhgen_finalize_checksum, bhgen_prefer_large_pages, bhgen_mpi_generate_verify

  interface
    integer(c_int) function bhgen_selftest() bind(C, name="bhgen_selftest")
      import :: c_int
    end function
    integer(c_int64_t) function bhgen_selftest_checksum() bind(C, name="bhgen_selftest_checksum")
      import :: c_int64_t
    end function
    integer(c_int64_t) function bhgen_selftest_golden() bind(C, name="bhgen_selftest_golden")
      import :: c_int64_t
    end function
    type(c_ptr) function c_bhgen_open(path) bind(C, name="bhgen_open")
      import :: c_ptr, c_char
      character(kind=c_char), dimension(*), intent(in) :: path
    end function
    subroutine bhgen_close(d) bind(C, name="bhgen_close")
      import :: c_ptr
      type(c_ptr), value :: d
    end subroutine
    integer(c_int64_t) function bhgen_total(d) bind(C, name="bhgen_total")
      import :: c_ptr, c_int64_t
      type(c_ptr), value :: d
    end function
    integer(c_int64_t) function bhgen_num_blocks(d) bind(C, name="bhgen_num_blocks")
      import :: c_ptr, c_int64_t
      type(c_ptr), value :: d
    end function
    real(c_double) function bhgen_G(d) bind(C, name="bhgen_G")
      import :: c_ptr, c_double
      type(c_ptr), value :: d
    end function
    subroutine bhgen_owned_blocks(d, lo, hi, b0, b1) bind(C, name="bhgen_owned_blocks")
      import :: c_ptr, c_int64_t
      type(c_ptr), value :: d
      integer(c_int64_t), value :: lo, hi
      integer(c_int64_t), intent(out) :: b0, b1
    end subroutine
    integer(c_int) function bhgen_generate_local(d, lo, hi, buf, moments, nthreads) bind(C, name="bhgen_generate_local")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*), moments(*)
      integer(c_int), value :: nthreads
    end function
    integer(c_int) function bhgen_finalize(d, all_moments, lo, hi, buf, nthreads) bind(C, name="bhgen_finalize")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      real(c_double), intent(in) :: all_moments(*)
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*)
      integer(c_int), value :: nthreads
    end function
    ! bhgen_finalize and bhgen_checksum in one pass over the memory (since 2.4)
    integer(c_int) function bhgen_finalize_checksum(d, all_moments, lo, hi, buf, nthreads, checksum) &
        bind(C, name="bhgen_finalize_checksum")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      real(c_double), intent(in) :: all_moments(*)
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*)
      integer(c_int), value :: nthreads
      integer(c_int64_t), intent(out) :: checksum
    end function
    ! optional: 2 MB pages for a large buffer that was not written yet, buf = c_loc(array) (since 2.4)
    subroutine bhgen_prefer_large_pages(buf, bytes) bind(C, name="bhgen_prefer_large_pages")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: buf
      integer(c_size_t), value :: bytes
    end subroutine
    integer(c_int64_t) function bhgen_checksum(buf, lo, hi, nthreads) bind(C, name="bhgen_checksum")
      import :: c_int64_t, c_double, c_int
      real(c_double), intent(in) :: buf(*)
      integer(c_int64_t), value :: lo, hi
      integer(c_int), value :: nthreads
    end function
    integer(c_int) function bhgen_generate_serial(d, lo, hi, buf, nthreads) bind(C, name="bhgen_generate_serial")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*)
      integer(c_int), value :: nthreads
    end function
    ! needs libbhgen_mpi; comm is the Fortran handle (use mpi: integer; mpi_f08: comm%MPI_VAL)
    integer(c_int) function bhgen_mpi_generate(d, comm, lo, hi, buf, nthreads) bind(C, name="bhgen_mpi_generate_f")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      integer(c_int), value :: comm
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*)
      integer(c_int), value :: nthreads
    end function
    ! generation and verification in one call (since 2.4); verified as from bhgen_mpi_verify
    integer(c_int) function bhgen_mpi_generate_verify(d, comm, lo, hi, buf, nthreads, checksum, verified) &
        bind(C, name="bhgen_mpi_generate_verify_f")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      integer(c_int), value :: comm
      integer(c_int64_t), value :: lo, hi
      real(c_double), intent(inout) :: buf(*)
      integer(c_int), value :: nthreads
      integer(c_int64_t), intent(out) :: checksum
      integer(c_int), intent(out) :: verified
    end function
    integer(c_int64_t) function bhgen_mpi_checksum(buf, lo, hi, comm, nthreads) bind(C, name="bhgen_mpi_checksum_f")
      import :: c_int64_t, c_double, c_int
      real(c_double), intent(in) :: buf(*)
      integer(c_int64_t), value :: lo, hi
      integer(c_int), value :: comm, nthreads
    end function
    integer(c_int) function bhgen_format(d) bind(C, name="bhgen_format")
      import :: c_ptr, c_int
      type(c_ptr), value :: d
    end function
    ! has = 1 if the file declares a checksum
    integer(c_int64_t) function bhgen_expected_checksum(d, has) bind(C, name="bhgen_expected_checksum")
      import :: c_ptr, c_int64_t, c_int
      type(c_ptr), value :: d
      integer(c_int), intent(out) :: has
    end function
    ! 0 match, 1 mismatch (message), -1 no declared checksum (warning); stop on > 0. One rank only.
    integer(c_int) function bhgen_check(d, checksum) bind(C, name="bhgen_check")
      import :: c_ptr, c_int64_t, c_int
      type(c_ptr), value :: d
      integer(c_int64_t), value :: checksum
    end function
    ! collective, needs libbhgen_mpi: returns as bhgen_check on every rank, rank 0 prints
    integer(c_int) function bhgen_mpi_verify(d, comm, buf, lo, hi, nthreads, checksum) bind(C, name="bhgen_mpi_verify_f")
      import :: c_ptr, c_int64_t, c_double, c_int
      type(c_ptr), value :: d
      integer(c_int), value :: comm
      real(c_double), intent(in) :: buf(*)
      integer(c_int64_t), value :: lo, hi
      integer(c_int), value :: nthreads
      integer(c_int64_t), intent(out) :: checksum
    end function
    type(c_ptr) function c_bhgen_version() bind(C, name="bhgen_version")
      import :: c_ptr
    end function
  end interface

contains

  ! version string of the linked library, e.g. "2.1.0"
  function bhgen_version() result(v)
    character(len=16) :: v
    character(kind=c_char), pointer :: p(:)
    integer :: i
    call c_f_pointer(c_bhgen_version(), p, [16])
    v = ' '
    do i = 1, 16
      if (p(i) == c_null_char) exit
      v(i:i) = p(i)
    end do
  end function

  type(c_ptr) function bhgen_open(path)
    character(len=*), intent(in) :: path
    bhgen_open = c_bhgen_open(trim(path)//c_null_char)
  end function

end module bhgen
