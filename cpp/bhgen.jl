# bhgen.jl - Julia wrapper for libbhgen 2.1 (ccall). Only partly tested: the benchmark code
# julia_dagger-bhgen calls the same C functions directly (src/bhgen_input.jl, argon, Julia 1.12.7).
#
#   include("bhgen.jl"); using .BHGen
#   BHGen.selftest() || error("bhgen selftest failed")
#   d = BHGen.open("plummer.sys")
#   buf = Matrix{Float64}(undef, 7, hi - lo)          # column k = global id lo + k - 1
#   BHGen.mpi_generate!(buf, d, comm, lo, hi)          # MPI.jl communicator, needs libbhgen_mpi
#   # or single process: BHGen.generate_serial!(buf, d, lo, hi)
module BHGen

const lib = get(ENV, "BHGEN_LIB", joinpath(@__DIR__, "libbhgen.so"))
const libmpi = get(ENV, "BHGEN_MPI_LIB", joinpath(@__DIR__, "libbhgen_mpi.so"))

mutable struct Dataset
    ptr::Ptr{Cvoid}
end

selftest() = ccall((:bhgen_selftest, lib), Cint, ()) == 1

function open(path::AbstractString)
    p = ccall((:bhgen_open, lib), Ptr{Cvoid}, (Cstring,), path)
    p == C_NULL && error("bhgen: cannot open $path")
    d = Dataset(p)
    finalizer(x -> ccall((:bhgen_close, lib), Cvoid, (Ptr{Cvoid},), x.ptr), d)
    return d
end

total(d::Dataset) = ccall((:bhgen_total, lib), UInt64, (Ptr{Cvoid},), d.ptr)
num_blocks(d::Dataset) = ccall((:bhgen_num_blocks, lib), UInt64, (Ptr{Cvoid},), d.ptr)
G(d::Dataset) = ccall((:bhgen_G, lib), Float64, (Ptr{Cvoid},), d.ptr)

function owned_blocks(d::Dataset, lo::Integer, hi::Integer)
    b0 = Ref{UInt64}(0); b1 = Ref{UInt64}(0)
    ccall((:bhgen_owned_blocks, lib), Cvoid, (Ptr{Cvoid}, UInt64, UInt64, Ref{UInt64}, Ref{UInt64}), d.ptr, lo, hi, b0, b1)
    return b0[], b1[]
end

function generate_local!(buf::Matrix{Float64}, moments::Matrix{Float64}, d::Dataset, lo, hi; nthreads=0)
    @assert size(buf) == (7, hi - lo)
    rc = ccall((:bhgen_generate_local, lib), Cint, (Ptr{Cvoid}, UInt64, UInt64, Ptr{Float64}, Ptr{Float64}, Cint),
               d.ptr, lo, hi, buf, moments, nthreads)
    rc == 0 || error("bhgen_generate_local: $rc")
    return buf
end

function finalize!(buf::Matrix{Float64}, all_moments::Matrix{Float64}, d::Dataset, lo, hi; nthreads=0)
    rc = ccall((:bhgen_finalize, lib), Cint, (Ptr{Cvoid}, Ptr{Float64}, UInt64, UInt64, Ptr{Float64}, Cint),
               d.ptr, all_moments, lo, hi, buf, nthreads)
    rc == 0 || error("bhgen_finalize: $rc")
    return buf
end

function generate_serial!(buf::Matrix{Float64}, d::Dataset, lo, hi; nthreads=0)
    @assert size(buf) == (7, hi - lo)
    rc = ccall((:bhgen_generate_serial, lib), Cint, (Ptr{Cvoid}, UInt64, UInt64, Ptr{Float64}, Cint), d.ptr, lo, hi, buf, nthreads)
    rc == 0 || error("bhgen_generate_serial: $rc")
    return buf
end

version() = unsafe_string(ccall((:bhgen_version, lib), Cstring, ()))
format(d::Dataset) = Int(ccall((:bhgen_format, lib), Cint, (Ptr{Cvoid},), d.ptr))

"Declared checksum of the data set file, or `nothing` for an older file without one."
function expected_checksum(d::Dataset)
    has = Ref{Cint}(0)
    v = ccall((:bhgen_expected_checksum, lib), UInt64, (Ptr{Cvoid}, Ref{Cint}), d.ptr, has)
    return has[] == 1 ? v : nothing
end

"0 match, 1 mismatch (message on stderr), -1 no declared checksum (warning). Throw on 1."
function check(d::Dataset, checksum::UInt64)
    r = Int(ccall((:bhgen_check, lib), Cint, (Ptr{Cvoid}, UInt64), d.ptr, checksum))
    r > 0 && error("bhgen: checksum mismatch")
    return r
end

checksum(buf::Matrix{Float64}, lo, hi; nthreads=0) =
    ccall((:bhgen_checksum, lib), UInt64, (Ptr{Float64}, UInt64, UInt64, Cint), buf, lo, hi, nthreads)

# MPI: pass the MPI.jl communicator. MPI.jl converts an MPI.Comm to the C handle
# type MPI.MPI_Comm in ccall; libbhgen_mpi must be built against the same MPI
# library that MPI.jl uses (MPIPreferences: system binary). Unverified.
function mpi_generate!(buf::Matrix{Float64}, d::Dataset, comm, lo, hi; nthreads=0)
    MPI = Main.MPI
    rc = ccall((:bhgen_mpi_generate, libmpi), Cint, (Ptr{Cvoid}, MPI.MPI_Comm, UInt64, UInt64, Ptr{Float64}, Cint),
               d.ptr, comm, lo, hi, buf, nthreads)
    rc == 0 || error("bhgen_mpi_generate: $rc")
    return buf
end

end # module
