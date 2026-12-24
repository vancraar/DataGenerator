// bhgen_tool - single-process driver for bhgen.hpp (libbhgen 2.4)
//
//   bhgen_tool DATASET write OUT.bin [--parts P]   PEPC binary (7 doubles per body)
//   bhgen_tool DATASET bench [--reps R]            time one pass, write nothing
//   bhgen_tool DATASET checksum                    print the checksum of the whole data set
//                                                  (bounded memory: 2 generations in chunks)
//   bhgen_tool DATASET info                        header lines as parsed (no generation)
//   bhgen_tool DATASET annotate OUT.sys            copy with the checksum and, for Plummer files, the
//                                                  corrections (then no global sum is needed to generate)
//   bhgen_tool --version
//
// write and checksum compare the result with the checksum the data set declares: exit code 4
// on a mismatch, a warning if the file declares none.
//
// --parts P emulates P processes in one program: the id range is cut into P
// uneven pieces (piece r ends at total*(r+1)^2/P^2), each piece is generated on
// its own in reverse order, and the owned block moments are concatenated in
// piece order (what MPI_Allgatherv does). The output must not depend on P or on
// the thread count.
#include "bhgen.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace bhgen;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 0 match, 4 mismatch; prints
static int report_check(const Dataset& d, const char* path, std::uint64_t h) {
    const int r = check_checksum(d, h);
    if (r > 0) { std::fprintf(stderr, "CHECKSUM MISMATCH: computed %016llx, %s declares %016llx\n", (unsigned long long)h, path, (unsigned long long)d.expected_checksum); return 4; }
    if (r < 0) std::fprintf(stderr, "warning: %s declares no checksum (older file); not verified\n", path);
    else std::printf("checksum matches the data set file\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--version")) { std::printf("bhgen_tool libbhgen %s format %s\n", VERSION_STRING, FORMAT_NAME); return 0; }
    if (argc < 3) { std::fprintf(stderr, "usage: %s DATASET write OUT [--parts P] | bench [--reps R] | checksum | annotate OUT | info\n", argv[0]); return 1; }
    if (!selftest()) { std::fprintf(stderr, "bhgen selftest FAILED (compiler/flags change results; use -ffp-contract=off)\n"); return 3; }
    Dataset d;
    try { d = read_dataset(argv[1]); } catch (const std::exception& e) { std::fprintf(stderr, "bhgen: %s\n", e.what()); return 2; }
    const std::string mode = argv[2];
    if (mode == "info") {
        std::printf("format %s\nbodies %llu\nblocks %llu\nsystems %zu\nn line %s\nchecksum line %s",
                    format_name(d.format), (unsigned long long)d.total, (unsigned long long)d.blocks,
                    d.sys.size(), d.has_n ? "yes" : "no", d.has_checksum ? "" : "no\n");
        if (d.has_checksum) std::printf("%016llx\n", (unsigned long long)d.expected_checksum);
        return 0;
    }
    const bool annotate = mode == "annotate" && argc == 4;
    if (mode == "checksum" || annotate) {
        // pass 1: all block moments, chunk by chunk; pass 2: generate, correct and hash each chunk
        const std::uint64_t step = 64 * BLOCK;
        std::vector<Moments> all(d.blocks), scratch_m;
        std::vector<double> scratch;
        for (std::uint64_t x = 0; d.blocks && x < d.total; x += step) {
            const std::uint64_t y = std::min(d.total, x + step);
            const auto [c0, c1] = owned_blocks(d, x, y); (void)c1;
            scratch.resize(std::size_t(RECORD) * (y - x));
            generate_local(d, x, y, scratch.data(), all.data() + c0);
        }
        std::uint64_t h = 0;
        for (std::uint64_t x = 0; x < d.total; x += step) {
            const std::uint64_t y = std::min(d.total, x + step);
            const auto [c0, c1] = owned_blocks(d, x, y);
            scratch.resize(std::size_t(RECORD) * (y - x));
            scratch_m.resize(c1 - c0);
            generate_local(d, x, y, scratch.data(), scratch_m.data());
            h += finalize_checksum(d, all.data(), x, y, scratch.data());
        }
        if (annotate) {
            std::ifstream in(argv[1]);
            std::ofstream out(argv[3]);
            std::string line; std::size_t system = 0; bool written = false;
            const bool shifts = d.format != THREE_DISK_FORMAT && d.format != SCENARIO_FORMAT && !d.has_shift;
            while (std::getline(in, line)) {
                std::istringstream words(line); std::string tag; words >> tag;
                if (tag == "checksum") continue;
                out << line << '\n';
                if ((tag == "format" || tag == "G") && !written && (d.format || tag == "G")) {
                    char t[32]; std::snprintf(t, sizeof t, "checksum %016llx\n", (unsigned long long)h); out << t; written = true;
                }
                if (tag == "system" && shifts) {
                    double c[6]; correction(d.sys[system++], all.data(), c);
                    out << "correction";
                    for (double v : c) { char t[40]; std::snprintf(t, sizeof t, " %a", v); out << t; }
                    out << '\n';
                }
            }
            if (!out) { std::fprintf(stderr, "cannot write %s\n", argv[3]); return 2; }
        }
        std::printf("%016llx\n", (unsigned long long)h);
        return report_check(d, argv[1], h);
    }
    int parts = 1, reps = 3;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--parts") && i + 1 < argc) parts = std::atoi(argv[++i]);
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    // uninitialised, so the first touch below places the pages with the threads that use them
    const std::size_t doubles = std::size_t(RECORD) * d.total;
    const std::unique_ptr<double[]> storage(new double[doubles]);
    double* const buf = storage.get();
    prefer_large_pages(buf, doubles * sizeof(double));

    if (mode == "write") {
        std::vector<std::uint64_t> cut(parts + 1);
        for (int r = 0; r <= parts; ++r) cut[r] = d.total * std::uint64_t(r) * std::uint64_t(r) / (std::uint64_t(parts) * parts);
        std::vector<std::vector<Moments>> owned(parts);
        for (int r = parts - 1; r >= 0; --r) {
            const auto [b0, b1] = owned_blocks(d, cut[r], cut[r + 1]);
            owned[r].resize(b1 - b0);
            generate_local(d, cut[r], cut[r + 1], buf + RECORD * cut[r], owned[r].data());
        }
        std::vector<Moments> all;
        for (auto& o : owned) all.insert(all.end(), o.begin(), o.end());
        if (all.size() != d.blocks) { std::fprintf(stderr, "block count mismatch\n"); return 2; }
        for (int r = 0; r < parts; ++r) finalize(d, all.data(), cut[r], cut[r + 1], buf + RECORD * cut[r]);
        std::FILE* f = std::fopen(argv[3], "wb");
        std::fwrite(buf, sizeof(double), doubles, f);
        std::fclose(f);
        const std::uint64_t h = checksum(buf, 0, d.total);
        std::printf("wrote %llu bodies (%d parts, %d threads) to %s, checksum %016llx\n", (unsigned long long)d.total,
                    parts, threads, argv[3], (unsigned long long)h);
        return report_check(d, argv[1], h);
    }

    if (mode == "bench") {
        #pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < std::int64_t(doubles); i += 512) buf[i] = 0.0;  // first touch
        std::vector<Moments> all(d.blocks);
        double best_g = 1e30, best_f = 1e30, best_c = 1e30, sink = 0;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now();
            generate_local(d, 0, d.total, buf, all.data());
            const double t1 = now();
            finalize(d, all.data(), 0, d.total, buf);
            const double t2 = now();
            sink += double(checksum(buf, 0, d.total) & 1);
            best_c = std::min(best_c, now() - t2);
            best_g = std::min(best_g, t1 - t0); best_f = std::min(best_f, t2 - t1);
            sink += buf[RECORD * (d.total / 2)];
        }
        const double n = double(d.total), t = best_g + best_f;
        std::printf("bodies %.0f threads %d reps %d\n", n, threads, reps);
        std::printf("generate %.3f s (%.1f ns/body/thread)  finalize %.3f s  total %.3f s = %.2f GB/s at 56 B/body  checksum %.3f s  (sink %g)\n",
                    best_g, best_g * threads / n * 1e9, best_f, t, n * 56.0 / t / 1e9, best_c, sink);
        return 0;
    }
    return 1;
}
