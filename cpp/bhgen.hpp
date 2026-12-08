// bhgen.hpp - reproducible, partition-independent Plummer generator (libbhgen 2.1.0)
//
// Header-only, C++17, no dependencies (MPI is used by the caller, not here).
//
// Reproducibility contract
//   * Body i depends only on (seed, global id i): its random numbers come from
//     Philox4x32-10 with key = seed and counter = (id, draw block, stream tag).
//   * The sampler uses only +, -, *, / and sqrt. IEEE 754 rounds these exactly,
//     so the bytes are the same on every IEEE machine and compiler, provided the
//     build does not fuse or reorder: compile with -ffp-contract=off and
//     without -ffast-math (no libm call is involved).
//   * The centre-of-mass / momentum correction of a system is a global sum. It
//     is defined on fixed blocks of BLOCK ids, summed in id order, and the block
//     sums are added in block order. A block belongs to the process that holds
//     its first id; that process sums it (generating the ids beyond its own
//     range if the block crosses the boundary). The block moments are then
//     all-gathered in process order, which is block order.
//
// One pass per process:
//   ds = read_dataset(file)
//   [B0,B1) = owned_blocks(ds, lo, hi)
//   generate_local(ds, lo, hi, buf, mom_owned)   // uncorrected states + owned block moments
//   MPI_Allgatherv(mom_owned -> mom_all)          // 7 doubles per block, in rank order
//   finalize(ds, mom_all, lo, hi, buf)            // correction applied in place
//
// The data set is defined by the dataset file (G, seed, systems as hex floats)
// together with this header. It is statistically a Plummer sphere per system,
// but it is a different sample than generate_plummer_data.py produces.

#pragma once
#if defined(__FAST_MATH__)
#error "bhgen.hpp must not be compiled with -ffast-math (results would not be reproducible)"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(__GLIBC__) || defined(__APPLE__)
#include <locale.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#define BHGEN_HAVE_STRTOD_L 1
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bhgen {

// Library version (API and file parser). The bytes a data set produces are defined by the
// generator format below, not by this number: 2.0 -> 2.1 changed no byte.
constexpr int VERSION_MAJOR = 2, VERSION_MINOR = 1, VERSION_PATCH = 0;
constexpr const char* VERSION_STRING = "2.1.0";
// Generator format: the sampling rules (Philox streams, sampler, BLOCK, correction). A data set
// file names it in its `format` line; a library refuses a format it does not implement.
constexpr int FORMAT = 2;
constexpr const char* FORMAT_NAME = "bhgen-plummer-2";

constexpr std::uint64_t BLOCK = 65536;                 // ids per reduction block (part of the spec)
constexpr std::uint32_t STREAM_PLUMMER = 0x504c4d32u;  // "PLM2"
constexpr int RECORD = 7;                              // x,y,z,vx,vy,vz,m (PEPC order)

// ---------------------------------------------------------------- Philox4x32-10
inline void philox4x32_10(const std::uint32_t in[4], const std::uint32_t key_in[2], std::uint32_t out[4]) {
    const std::uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    std::uint32_t c0 = in[0], c1 = in[1], c2 = in[2], c3 = in[3], k0 = key_in[0], k1 = key_in[1];
    for (int round = 0; round < 10; ++round) {
        if (round > 0) { k0 += W0; k1 += W1; }
        const std::uint64_t p0 = std::uint64_t(M0) * c0, p1 = std::uint64_t(M1) * c2;
        const std::uint32_t n0 = std::uint32_t(p1 >> 32) ^ c1 ^ k0, n1 = std::uint32_t(p1);
        const std::uint32_t n2 = std::uint32_t(p0 >> 32) ^ c3 ^ k1, n3 = std::uint32_t(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// Uniform doubles in [0, 1) with 53 random bits, for one body.
class Stream {
public:
    Stream(std::uint64_t seed, std::uint64_t id, std::uint32_t tag) {
        key_[0] = std::uint32_t(seed); key_[1] = std::uint32_t(seed >> 32);
        ctr_[0] = std::uint32_t(id); ctr_[1] = std::uint32_t(id >> 32); ctr_[2] = 0; ctr_[3] = tag;
    }
    double next() {
        if (pos_ >= 4) { philox4x32_10(ctr_, key_, buf_); ++ctr_[2]; pos_ = 0; }
        const std::uint32_t a = buf_[pos_] >> 5, b = buf_[pos_ + 1] >> 6;
        pos_ += 2;
        return (double(a) * 67108864.0 + double(b)) * (1.0 / 9007199254740992.0);
    }
private:
    std::uint32_t key_[2], ctr_[4], buf_[4] = {0, 0, 0, 0};
    int pos_ = 4;
};

// nthreads: 0 = OpenMP default, 1 = serial (for callers that run inside their
// own task or thread pool), n = n OpenMP threads. Results never depend on it.
inline int resolve_threads(int n) {
#ifdef _OPENMP
    return n > 0 ? n : omp_get_max_threads();
#else
    (void)n; return 1;
#endif
}

// ---------------------------------------------------------------- data set
struct PlummerSystem {
    std::uint64_t first_id, n;   // global id of the first body, bodies in the system
    double total_mass, scale_radius, cutoff_radius;  // cutoff <= 0: none
    double pos[3], vel[3];       // centre of the system (resolved from orbits)
    bool correct_com, correct_momentum;
    std::uint64_t first_block;   // global index of the system's first reduction block
};

struct Dataset {
    double G = 0;
    std::uint64_t seed = 0, total = 0, blocks = 0;
    std::vector<PlummerSystem> sys;
    // header lines of a v2.1 file (absent in older files: format = 0, has_checksum = false)
    int format = 0;                    // FORMAT if the file has a `format` line
    bool has_n = false, has_checksum = false;
    std::uint64_t n_declared = 0, expected_checksum = 0;
};

inline std::uint64_t num_blocks(const PlummerSystem& s) { return (s.n + BLOCK - 1) / BLOCK; }

// File format (see plummer_systems.py): one item per line, '#' starts a comment.
//   format bhgen-plummer-2        generator format (optional for old files, then a warning at verify)
//   n <N>                         number of bodies, must equal the sum over the systems
//   checksum <16 hex digits>      expected bhgen checksum of the whole data set
//   G <float>
//   seed <uint64>
//   system <first_id> <n> <total_mass> <scale_radius> <cutoff|0> px py pz vx vy vz <com 0|1> <mom 0|1>
// Floats are hex floats (exact). Parsing is strict: an unknown tag, a malformed or missing number,
// extra tokens, a repeated header line or an inconsistent n is an error (std::runtime_error with
// file and line). Numbers are parsed in the "C" locale, independent of the caller's setlocale.
namespace detail {
inline double parse_double(const std::string& t, bool& ok) {
    if (t.empty()) { ok = false; return 0; }
    const char* b = t.c_str(); char* e = nullptr;
#ifdef BHGEN_HAVE_STRTOD_L
    static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", (locale_t)0);
    const double v = c_locale ? strtod_l(b, &e, c_locale) : std::strtod(b, &e);
#else
    const double v = std::strtod(b, &e);
#endif
    ok = (e == b + t.size());
    return v;
}
// unsigned decimal; no sign, no blanks, no overflow
inline std::uint64_t parse_u64(const std::string& t, bool& ok, int base = 10) {
    ok = !t.empty() && t.size() <= 20;
    std::uint64_t v = 0;
    for (char c : t) {
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (base == 16 && c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else { ok = false; break; }
        if (v > (~std::uint64_t(0) - std::uint64_t(d)) / std::uint64_t(base)) { ok = false; break; }
        v = v * std::uint64_t(base) + std::uint64_t(d);
    }
    return ok ? v : 0;
}
}  // namespace detail

inline Dataset read_dataset(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Dataset d; std::string line;
    bool have_G = false, have_seed = false, have_format = false;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        auto fail = [&](const std::string& what) -> void {
            throw std::runtime_error(path + ":" + std::to_string(lineno) + ": " + what);
        };
        if (auto h = line.find('#'); h != std::string::npos) line.resize(h);
        std::istringstream ls(line);
        std::vector<std::string> tok; std::string t;
        while (ls >> t) tok.push_back(t);
        if (tok.empty()) continue;
        const std::string& tag = tok[0];
        auto want = [&](std::size_t n) { if (tok.size() != n) fail("'" + tag + "' needs " + std::to_string(n - 1) + " value(s), got " + std::to_string(tok.size() - 1)); };
        auto dbl = [&](std::size_t i) { bool ok; double v = detail::parse_double(tok[i], ok); if (!ok) fail("bad number '" + tok[i] + "'"); return v; };
        auto u64 = [&](std::size_t i) { bool ok; std::uint64_t v = detail::parse_u64(tok[i], ok); if (!ok) fail("bad unsigned integer '" + tok[i] + "'"); return v; };
        auto flag = [&](std::size_t i) { if (tok[i] != "0" && tok[i] != "1") fail("flag must be 0 or 1, got '" + tok[i] + "'"); return tok[i] == "1"; };
        if (tag == "format") {
            want(2);
            if (have_format) fail("repeated 'format'");
            if (tok[1] != FORMAT_NAME) fail("unsupported generator format '" + tok[1] + "' (this is libbhgen " + VERSION_STRING + ", format " + FORMAT_NAME + ")");
            d.format = FORMAT; have_format = true;
        } else if (tag == "n") {
            want(2);
            if (d.has_n) fail("repeated 'n'");
            d.n_declared = u64(1); d.has_n = true;
        } else if (tag == "checksum") {
            want(2);
            if (d.has_checksum) fail("repeated 'checksum'");
            std::string h = tok[1];
            if (h.size() == 18 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
            bool ok = h.size() == 16;
            const std::uint64_t v = ok ? detail::parse_u64(h, ok, 16) : 0;
            if (!ok) fail("checksum must be 16 hex digits, got '" + tok[1] + "'");
            d.expected_checksum = v; d.has_checksum = true;
        } else if (tag == "G") {
            want(2);
            if (have_G) fail("repeated 'G'");
            d.G = dbl(1); have_G = true;
        } else if (tag == "seed") {
            want(2);
            if (have_seed) fail("repeated 'seed'");
            d.seed = u64(1); have_seed = true;
        } else if (tag == "system") {
            want(14);
            PlummerSystem p{};
            p.first_id = u64(1); p.n = u64(2);
            p.total_mass = dbl(3); p.scale_radius = dbl(4); p.cutoff_radius = dbl(5);
            for (int k = 0; k < 3; ++k) p.pos[k] = dbl(6 + std::size_t(k));
            for (int k = 0; k < 3; ++k) p.vel[k] = dbl(9 + std::size_t(k));
            p.correct_com = flag(12); p.correct_momentum = flag(13);
            if (p.n == 0) fail("system with 0 bodies");
            if (!(p.total_mass > 0) || !(p.scale_radius > 0)) fail("total_mass and scale_radius must be positive");
            if (p.first_id != d.total) fail("systems must be consecutive (first_id " + std::to_string(p.first_id) + ", expected " + std::to_string(d.total) + ")");
            p.first_block = d.blocks;
            d.total += p.n; d.blocks += num_blocks(p);
            d.sys.push_back(p);
        } else {
            fail("unknown tag '" + tag + "'");
        }
    }
    if (in.bad()) throw std::runtime_error("read error in " + path);
    if (!have_G) throw std::runtime_error(path + ": missing 'G'");
    if (!have_seed) throw std::runtime_error(path + ": missing 'seed'");
    if (d.sys.empty()) throw std::runtime_error(path + ": no systems");
    if (d.has_n && d.n_declared != d.total)
        throw std::runtime_error(path + ": 'n " + std::to_string(d.n_declared) + "' does not match the systems (" + std::to_string(d.total) + " bodies)");
    return d;
}

// ---------------------------------------------------------------- sampler
// Local (uncorrected, relative to the system centre) state of body `local`.
// Only +, -, *, /, sqrt.
inline void plummer_local(const PlummerSystem& s, double G, std::uint64_t seed, std::uint64_t local, double o[RECORD]) {
    Stream rng(seed, s.first_id + local, STREAM_PLUMMER);
    // Radius: enclosed mass fraction M(r)/M = t^3 with t = r / sqrt(r^2 + a^2).
    // The maximum of three uniforms has CDF t^3, so r = a t / sqrt(1 - t^2).
    const double a = s.scale_radius;
    const double tcut = s.cutoff_radius > 0.0
        ? s.cutoff_radius / std::sqrt(s.cutoff_radius * s.cutoff_radius + a * a) : 1.0;
    double t;
    do {
        const double r1 = rng.next(), r2 = rng.next(), r3 = rng.next();  // explicit order
        t = std::max(r1, std::max(r2, r3));
    } while (!(t < tcut));            // rejects t >= cutoff (and t == 1)
    const double radius = a * t / std::sqrt(1.0 - t * t);

    // Isotropic direction (Marsaglia 1972): (2u sqrt(1-S), 2v sqrt(1-S), 1-2S), S = u^2+v^2 < 1.
    auto direction = [&](double f, double* out) {
        double u, v, S;
        do {
            u = 2.0 * rng.next() - 1.0;
            v = 2.0 * rng.next() - 1.0;
            S = u * u + v * v;
        } while (!(S < 1.0) || S == 0.0);
        const double h = 2.0 * std::sqrt(1.0 - S);
        out[0] = (u * h) * f; out[1] = (v * h) * f; out[2] = (1.0 - 2.0 * S) * f;
    };
    direction(radius, o);

    // Speed: q = v / v_esc with density q^2 (1 - q^2)^(7/2) (Aarseth, Henon & Wielen 1974).
    double q;
    for (;;) {
        q = rng.next();
        const double w = 1.0 - q * q;
        const double g = q * q * (w * w * w * std::sqrt(w));
        if (0.1 * rng.next() <= g) break;
    }
    const double potential = G * s.total_mass / std::sqrt(radius * radius + a * a);
    direction(q * std::sqrt(2.0 * potential), o + 3);
    o[6] = s.total_mass / double(s.n);
}

struct Moments { double m = 0, mx = 0, my = 0, mz = 0, mvx = 0, mvy = 0, mvz = 0; };
static_assert(sizeof(Moments) == 7 * sizeof(double), "Moments must be 7 packed doubles (C ABI)");

inline void add_body(Moments& mo, const double* p) {
    const double m = p[6];
    mo.m += m;
    mo.mx += m * p[0]; mo.my += m * p[1]; mo.mz += m * p[2];
    mo.mvx += m * p[3]; mo.mvy += m * p[4]; mo.mvz += m * p[5];
}

// Blocks owned by the global id range [lo, hi): those whose first id lies in it.
inline std::pair<std::uint64_t, std::uint64_t> owned_blocks(const Dataset& d, std::uint64_t lo, std::uint64_t hi) {
    std::uint64_t b0 = d.blocks, b1 = d.blocks;
    bool first = true;
    for (const auto& s : d.sys) {
        for (std::uint64_t b = 0; b < num_blocks(s); ++b) {
            const std::uint64_t id = s.first_id + b * BLOCK;
            if (id >= lo && id < hi) {
                if (first) { b0 = s.first_block + b; first = false; }
                b1 = s.first_block + b + 1;
            }
        }
    }
    if (first) b0 = b1 = 0;
    return {b0, b1};
}

// Phase 1: uncorrected local states of ids [lo, hi) into buf (RECORD doubles
// each, buf[0] = id lo), and the moments of the owned blocks into mom
// (size owned_blocks().second - .first). OpenMP inside.
inline void generate_local(const Dataset& d, std::uint64_t lo, std::uint64_t hi, double* buf, Moments* mom, int nthreads = 0) {
    const int nt = resolve_threads(nthreads); (void)nt;
    // which system each id belongs to: loop per system
    for (const auto& s : d.sys) {
        const std::uint64_t a = std::max(lo, s.first_id), e = std::min(hi, s.first_id + s.n);
        if (a >= e) continue;
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (std::int64_t i = std::int64_t(a); i < std::int64_t(e); ++i)
            plummer_local(s, d.G, d.seed, std::uint64_t(i) - s.first_id, buf + RECORD * (std::uint64_t(i) - lo));
    }
    const auto [b0, b1] = owned_blocks(d, lo, hi);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (std::int64_t gb = std::int64_t(b0); gb < std::int64_t(b1); ++gb) {
        const PlummerSystem* s = nullptr;
        for (const auto& t : d.sys) if (std::uint64_t(gb) >= t.first_block && std::uint64_t(gb) < t.first_block + num_blocks(t)) s = &t;
        const std::uint64_t b = std::uint64_t(gb) - s->first_block;
        const std::uint64_t l0 = b * BLOCK, l1 = std::min(s->n, l0 + BLOCK);
        Moments mo; double tmp[RECORD];
        for (std::uint64_t l = l0; l < l1; ++l) {
            const std::uint64_t id = s->first_id + l;
            if (id < hi) add_body(mo, buf + RECORD * (id - lo));
            else { plummer_local(*s, d.G, d.seed, l, tmp); add_body(mo, tmp); }  // block crosses the end of the range
        }
        mom[std::uint64_t(gb) - b0] = mo;
    }
}

// Phase 2: with the moments of all blocks (block order), apply each system's
// correction and centre to ids [lo, hi) in place.
inline void finalize(const Dataset& d, const Moments* all, std::uint64_t lo, std::uint64_t hi, double* buf, int nthreads = 0) {
    const int nt = resolve_threads(nthreads); (void)nt;
    for (const auto& s : d.sys) {
        const std::uint64_t a = std::max(lo, s.first_id), e = std::min(hi, s.first_id + s.n);
        if (a >= e) continue;
        Moments t;
        for (std::uint64_t b = 0; b < num_blocks(s); ++b) {
            const Moments& m = all[s.first_block + b];
            t.m += m.m; t.mx += m.mx; t.my += m.my; t.mz += m.mz; t.mvx += m.mvx; t.mvy += m.mvy; t.mvz += m.mvz;
        }
        const double inv = 1.0 / t.m;
        double dx[3] = {0, 0, 0}, dv[3] = {0, 0, 0};
        if (s.correct_com) { dx[0] = t.mx * inv; dx[1] = t.my * inv; dx[2] = t.mz * inv; }
        if (s.correct_momentum) { dv[0] = t.mvx * inv; dv[1] = t.mvy * inv; dv[2] = t.mvz * inv; }
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (std::int64_t i = std::int64_t(a); i < std::int64_t(e); ++i) {
            double* o = buf + RECORD * (std::uint64_t(i) - lo);
            for (int k = 0; k < 3; ++k) {
                o[k] = s.pos[k] + (o[k] - dx[k]);
                o[3 + k] = s.vel[k] + (o[3 + k] - dv[k]);
            }
        }
    }
}

// Partition-independent checksum: sum (mod 2^64) over bodies of FNV-1a of the
// body's 56 bytes, started from a value mixed with its global id.
inline std::uint64_t checksum(const double* buf, std::uint64_t lo, std::uint64_t hi, int nthreads = 0) {
    const int nt = resolve_threads(nthreads); (void)nt;
    std::uint64_t sum = 0;
    #pragma omp parallel for reduction(+ : sum) schedule(static) num_threads(nt)
    for (std::int64_t i = std::int64_t(lo); i < std::int64_t(hi); ++i) {
        std::uint64_t h = 1469598103934665603ull ^ (std::uint64_t(i) * 0x9E3779B97F4A7C15ull);
        const unsigned char* p = reinterpret_cast<const unsigned char*>(buf + RECORD * (std::uint64_t(i) - lo));
        for (int k = 0; k < RECORD * 8; ++k) { h ^= p[k]; h *= 1099511628211ull; }
        sum += h;
    }
    return sum;
}

// Compare the checksum of the whole data set with the value the data set file declares.
// Returns 0 if they match, 1 if they differ, -1 if the file declares no checksum (older file).
inline int check_checksum(const Dataset& d, std::uint64_t computed) {
    if (!d.has_checksum) return -1;
    return computed == d.expected_checksum ? 0 : 1;
}

// Self-test: a fixed built-in data set (2 systems, 70,000 bodies, cutoff,
// correction on, a block crossing the end of a split) against a golden
// checksum. Call it at start-up of every code that includes this header: it
// fails when the compiler or flags (FMA contraction, fast-math, x87) change a
// single bit. Returns true on success. Single process, takes a few ms.
constexpr std::uint64_t SELFTEST_GOLDEN = 0x9695a42a47eaff03ull;  // GCC 15.2 / clang 21, -ffp-contract=off
inline std::uint64_t selftest_checksum() {
    Dataset d;
    d.G = 0x1.4429028df5e05p-48; d.seed = 20261201;
    PlummerSystem a{0, 66000, 8000.0, 8.0, 80.0, {0, 0, 0}, {0, 0, 0}, true, true, 0};
    PlummerSystem b{66000, 4000, 3000.0, 5.0, 0.0, {77.9, 45.0, 10.0}, {-0.00059, 0.0001, 0.0}, true, false, 2};
    d.sys = {a, b}; d.total = 70000; d.blocks = 3;
    std::vector<double> buf(std::size_t(RECORD) * d.total);
    std::vector<Moments> all(d.blocks);
    // two "ranks" [0, 40000) and [40000, 70000): block 0 crosses the split
    const std::uint64_t cut = 40000;
    auto o0 = owned_blocks(d, 0, cut), o1 = owned_blocks(d, cut, d.total);
    generate_local(d, 0, cut, buf.data(), all.data() + o0.first);
    generate_local(d, cut, d.total, buf.data() + RECORD * cut, all.data() + o1.first);
    finalize(d, all.data(), 0, cut, buf.data());
    finalize(d, all.data(), cut, d.total, buf.data() + RECORD * cut);
    return checksum(buf.data(), 0, d.total);
}
inline bool selftest() { return selftest_checksum() == SELFTEST_GOLDEN; }

}  // namespace bhgen
