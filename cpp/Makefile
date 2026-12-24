# libbhgen 2.4 - reproducible particle generators
#
#   make            libbhgen.a libbhgen.so  (+ libbhgen_mpi.a/.so if mpicxx exists)
#   make tools      bhgen_tool (+ bhgen_mpi): drivers, `bhgen_tool X.sys checksum`
#   make test       parser / C / Fortran / chunk tests (single process)
#   make install PREFIX=dir   headers, bhgen.f90, bhgen.jl, libraries and tools in one directory
#
# The flags of the library are fixed here on purpose: the results depend on
# them (no FMA contraction, no fast-math), and they must not depend on the
# flags of the code that links the library. Only ARCH may be changed; it does
# not change the results (verified: AVX2, AVX-512, KNL, Zen 1). The library
# checks itself at run time with bhgen_selftest().

CXX      ?= g++
MPICXX   ?= mpicxx
ARCH     ?= -march=native
override BHGEN_FLAGS := -std=c++17 -O3 -ffp-contract=off -fno-fast-math -fno-math-errno -fopenmp -fPIC $(ARCH)

HAVE_MPI := $(shell command -v $(MPICXX) >/dev/null 2>&1 && echo yes)
LIBS := libbhgen.a libbhgen.so
CPP_HEADERS := bhgen.hpp bhgen_batch.hpp bhgen_scenario.hpp bhgen_three_disk.hpp bhgen_three_disk_normal.hpp
ifeq ($(HAVE_MPI),yes)
LIBS += libbhgen_mpi.a libbhgen_mpi.so
endif

all: $(LIBS)

bhgen_c.o: bhgen_c.cpp $(CPP_HEADERS) bhgen.h
	$(CXX) $(BHGEN_FLAGS) -c $< -o $@

bhgen_mpi_c.o: bhgen_mpi_c.cpp bhgen_mpi.h bhgen.h
	$(MPICXX) $(BHGEN_FLAGS) -c $< -o $@

libbhgen.a: bhgen_c.o
	ar rcs $@ $^
libbhgen.so: bhgen_c.o
	$(CXX) -shared -fopenmp -o $@ $^
libbhgen_mpi.a: bhgen_mpi_c.o
	ar rcs $@ $^
libbhgen_mpi.so: bhgen_mpi_c.o libbhgen.so
	$(MPICXX) -shared -fopenmp -o $@ bhgen_mpi_c.o -L. -lbhgen -Wl,-rpath,'$$ORIGIN'

# ---- drivers (built with the fixed flags: they include the header)
bhgen_tool: bhgen_tool.cpp $(CPP_HEADERS)
	$(CXX) $(BHGEN_FLAGS) $< -o $@
bhgen_mpi: bhgen_mpi.cpp $(CPP_HEADERS)
	$(MPICXX) $(BHGEN_FLAGS) -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 $< -o $@
TOOLS := bhgen_tool
ifeq ($(HAVE_MPI),yes)
TOOLS += bhgen_mpi
endif
tools: $(TOOLS)

# flat layout, as the codes expect it (BHGEN_DIR / BHGEN_ROOT: headers and libraries in one directory)
PREFIX ?= install
install: $(LIBS) $(TOOLS)
	mkdir -p $(PREFIX)
	cp bhgen.h bhgen_mpi.h $(CPP_HEADERS) bhgen.f90 bhgen.jl $(LIBS) $(TOOLS) $(PREFIX)/

# ---- tests (the test programs are built with hostile flags on purpose)
test_c: tests/test_c.c libbhgen.a bhgen.h
	gcc -O3 -march=native -ffast-math -I. $< libbhgen.a -lstdc++ -lm -fopenmp -o $@
test_f: tests/test_f.f90 bhgen.f90 libbhgen.a
	gfortran -O3 -march=native -ffast-math -J tests bhgen.f90 $< libbhgen.a -lstdc++ -lm -fopenmp -o $@
test_mpi: tests/test_mpi.c libbhgen_mpi.a libbhgen.a
	mpicc -O3 -march=native -ffast-math -I. $< libbhgen_mpi.a libbhgen.a -lstdc++ -lm -fopenmp -o $@
test_mpi_f: tests/test_mpi_f.f90 bhgen.f90 libbhgen_mpi.a libbhgen.a
	mpifort -O3 -march=native -ffast-math -J tests bhgen.f90 $< libbhgen_mpi.a libbhgen.a -lstdc++ -lm -fopenmp -o $@

test_parse: tests/test_parse.c libbhgen.a bhgen.h
	gcc -O3 -march=native -ffast-math -I. $< libbhgen.a -lstdc++ -lm -fopenmp -o $@

# batched kernels against the scalar definitions, scenarios, declared corrections, any-id access
test_scenario: tests/test_scenario.cpp $(CPP_HEADERS)
	$(CXX) $(BHGEN_FLAGS) -Wall -Wextra -I. $< -o $@

# two.sys: file of 2.0 (no format/n/checksum lines; must still work, with a warning);
# two_v21.sys: the same systems with the 2.1 lines; two_wrong.sys: wrong declared checksum (must fail)
test: test_c test_f test_parse test_scenario bhgen_tool
	mkdir -p tests/tmp && ./test_parse tests/tmp 2>/dev/null
	./test_scenario tests/two_v21.sys models/4myr-43200.sys models/5myr-43200.sys tests/tmp
	./bhgen_tool tests/two_v21.sys annotate tests/tmp/two_v23.sys && ./test_scenario --annotated tests/two_v21.sys tests/tmp/two_v23.sys
	./test_c tests/tmp/two_v23.sys 846c790bf295111b
	./test_c tests/two.sys 846c790bf295111b && ./test_f tests/two.sys
	./test_c tests/two_v21.sys 846c790bf295111b && ./test_f tests/two_v21.sys
	@if ./test_c tests/two_wrong.sys >/dev/null 2>&1; then echo "two_wrong.sys ACCEPTED (C)"; exit 1; else echo "two_wrong.sys rejected (C, ok)"; fi
	@if ./test_f tests/two_wrong.sys >/dev/null 2>&1; then echo "two_wrong.sys ACCEPTED (Fortran)"; exit 1; else echo "two_wrong.sys rejected (Fortran, ok)"; fi
	@echo "ALL TESTS PASSED"

clean:
	rm -f *.o *.a *.so test_c test_f test_mpi test_mpi_f test_parse test_scenario bhgen_tool bhgen_mpi tests/*.mod tests/tmp/*.sys

.PHONY: all tools install test clean
