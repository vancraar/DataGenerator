// bhgen_c.cpp - C ABI of bhgen.hpp. Compiled only by the Makefile, with fixed flags.
#include "bhgen.h"
#include "bhgen.hpp"

#include <cinttypes>
#include <new>
#include <string>

struct bhgen_dataset { bhgen::Dataset d; std::string path; };

static_assert(BHGEN_VERSION_MAJOR == bhgen::VERSION_MAJOR && BHGEN_VERSION_MINOR == bhgen::VERSION_MINOR &&
              BHGEN_VERSION_PATCH == bhgen::VERSION_PATCH && BHGEN_FORMAT == bhgen::FORMAT, "bhgen.h and bhgen.hpp differ in version");

static_assert(sizeof(bhgen::Moments) == BHGEN_RECORD * sizeof(double), "moment layout");
static_assert(BHGEN_SCENARIO_FORMAT == bhgen::SCENARIO_FORMAT, "scenario format ID");
static_assert(BHGEN_THREE_DISK_FORMAT == bhgen::THREE_DISK_FORMAT, "Three Disk format ID");

extern "C" {

int bhgen_selftest(void) { return bhgen::selftest() ? 1 : 0; }
uint64_t bhgen_selftest_checksum(void) { return bhgen::selftest_checksum(); }
uint64_t bhgen_selftest_golden(void) { return bhgen::SELFTEST_GOLDEN; }
const char* bhgen_version(void) { return bhgen::VERSION_STRING; }

bhgen_dataset* bhgen_open(const char* path) {
    try {
        auto* h = new bhgen_dataset;
        h->path = path;
        try {
            h->d = bhgen::read_dataset(path);
        } catch (...) { delete h; throw; }
        return h;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bhgen: %s\n", e.what());
        return nullptr;
    }
}
void bhgen_close(bhgen_dataset* d) { delete d; }

uint64_t bhgen_total(const bhgen_dataset* d) { return d->d.total; }
uint64_t bhgen_num_blocks(const bhgen_dataset* d) { return d->d.blocks; }
double bhgen_G(const bhgen_dataset* d) { return d->d.G; }
int bhgen_format(const bhgen_dataset* d) { return d->d.format; }

uint64_t bhgen_expected_checksum(const bhgen_dataset* d, int* has) {
    if (has) *has = d->d.has_checksum ? 1 : 0;
    return d->d.has_checksum ? d->d.expected_checksum : 0;
}

int bhgen_check(const bhgen_dataset* d, uint64_t checksum) {
    const int r = bhgen::check_checksum(d->d, checksum);
    if (r > 0)
        std::fprintf(stderr, "bhgen: CHECKSUM MISMATCH for %s: computed %016" PRIx64 ", the data set declares %016" PRIx64
                     " (wrong library build, wrong ranges, or a damaged data set)\n", d->path.c_str(), checksum, d->d.expected_checksum);
    else if (r < 0)
        std::fprintf(stderr, "bhgen: warning: %s declares no checksum (file older than libbhgen 2.1); computed %016" PRIx64
                     " cannot be verified automatically\n", d->path.c_str(), checksum);
    return r;
}

void bhgen_owned_blocks(const bhgen_dataset* d, uint64_t lo, uint64_t hi, uint64_t* b0, uint64_t* b1) {
    const auto r = bhgen::owned_blocks(d->d, lo, hi);
    *b0 = r.first; *b1 = r.second;
}

int bhgen_generate_local(const bhgen_dataset* d, uint64_t lo, uint64_t hi, double* buf, double* moments, int nthreads) {
    if (lo > hi || hi > d->d.total) return 1;
    bhgen::generate_local(d->d, lo, hi, buf, reinterpret_cast<bhgen::Moments*>(moments), nthreads);
    return 0;
}

int bhgen_finalize(const bhgen_dataset* d, const double* all, uint64_t lo, uint64_t hi, double* buf, int nthreads) {
    if (lo > hi || hi > d->d.total) return 1;
    bhgen::finalize(d->d, reinterpret_cast<const bhgen::Moments*>(all), lo, hi, buf, nthreads);
    return 0;
}

int bhgen_finalize_checksum(const bhgen_dataset* d, const double* all, uint64_t lo, uint64_t hi, double* buf,
                            int nthreads, uint64_t* checksum) {
    if (lo > hi || hi > d->d.total) return 1;
    *checksum = bhgen::finalize_checksum(d->d, reinterpret_cast<const bhgen::Moments*>(all), lo, hi, buf, nthreads);
    return 0;
}

void bhgen_prefer_large_pages(void* buf, size_t bytes) { bhgen::prefer_large_pages(buf, bytes); }

int bhgen_generate_ids(const bhgen_dataset* d, const uint64_t* ids, uint64_t n, uint64_t step, double* out, int nthreads) {
    return bhgen::generate_ids(d->d, ids, n, step, out, nthreads) ? 0 : 1;
}

int bhgen_generate_step(const bhgen_dataset* d, uint64_t step, uint64_t lo, uint64_t hi, double* buf, int nthreads) {
    if (lo > hi || hi > d->d.total || d->d.format != bhgen::SCENARIO_FORMAT) return 1;
    bhgen::generate_step(d->d, step, lo, hi, buf, nthreads);
    return 0;
}

uint64_t bhgen_checksum(const double* buf, uint64_t lo, uint64_t hi, int nthreads) {
    return bhgen::checksum(buf, lo, hi, nthreads);
}

int bhgen_all_moments(const bhgen_dataset* d, double* all_moments, int nthreads) {
    if (d->d.blocks == 0) return 0;
    auto* all = reinterpret_cast<bhgen::Moments*>(all_moments);
    const std::uint64_t step = 64 * bhgen::BLOCK;
    std::vector<double> scratch;
    for (std::uint64_t x = 0; x < d->d.total; x += step) {
        const std::uint64_t y = std::min(d->d.total, x + step);
        auto [c0, c1] = bhgen::owned_blocks(d->d, x, y);
        scratch.resize(std::size_t(BHGEN_RECORD) * (y - x));
        bhgen::generate_local(d->d, x, y, scratch.data(), all + c0, nthreads);
    }
    return 0;
}

int bhgen_generate_serial(const bhgen_dataset* d, uint64_t lo, uint64_t hi, double* buf, int nthreads) {
    if (lo > hi || hi > d->d.total) return 1;
    if (d->d.blocks == 0) return bhgen_generate_local(d, lo, hi, buf, nullptr, nthreads);
    // the moments of blocks outside [lo, hi) are produced by generating those
    // ranges into a scratch buffer chunk by chunk
    std::vector<bhgen::Moments> all(d->d.blocks);
    auto [b0, b1] = bhgen::owned_blocks(d->d, lo, hi);
    bhgen::generate_local(d->d, lo, hi, buf, all.data() + b0, nthreads);
    const std::uint64_t step = 64 * bhgen::BLOCK;
    std::vector<double> scratch;
    auto fill = [&](std::uint64_t a, std::uint64_t e) {  // blocks owned by ids [a, e)
        for (std::uint64_t x = a; x < e; x += step) {
            const std::uint64_t y = std::min(e, x + step);
            auto [c0, c1] = bhgen::owned_blocks(d->d, x, y);
            if (c0 == c1) continue;
            scratch.resize(std::size_t(BHGEN_RECORD) * (y - x));
            bhgen::generate_local(d->d, x, y, scratch.data(), all.data() + c0, nthreads);
        }
    };
    fill(0, lo);
    fill(hi, d->d.total);
    bhgen::finalize(d->d, all.data(), lo, hi, buf, nthreads);
    return 0;
}

}  // extern "C"
