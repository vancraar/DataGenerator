! single-process test of libbhgen from Fortran (built with -ffast-math on purpose)
program test_f
  use, intrinsic :: iso_c_binding
  use bhgen
  implicit none
  type(c_ptr) :: d
  integer(c_int64_t) :: n, h
  real(c_double), allocatable :: buf(:, :)
  character(len=512) :: path
  call get_command_argument(1, path)
  if (bhgen_selftest() /= 1) stop "selftest FAILED"
  d = bhgen_open(path)
  if (.not. c_associated(d)) stop "cannot open data set"
  n = bhgen_total(d)
  allocate(buf(7, n))
  if (bhgen_generate_serial(d, 0_c_int64_t, n, buf, 0) /= 0) stop "generate failed"
  h = bhgen_checksum(buf, 0_c_int64_t, n, 0)
  write(*, '(a, z16.16, a, i0, a, es24.16)') "fortran: checksum ", h, "  bodies ", n, "  x(1) ", buf(1, 1)
  write(*, '(a, a, a, i0)') "fortran: libbhgen ", trim(bhgen_version()), ", format ", bhgen_format(d)
  if (bhgen_check(d, h) > 0) error stop "checksum mismatch"
  call bhgen_close(d)
end program
