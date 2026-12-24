// bhgen_batch.hpp - batched kernels of libbhgen. Same bytes as the scalar definitions
// (plummer_local, disk_body, FNV-1a per body), computed for many bodies at once in plain
// loops that the compiler can vectorise. Only the 32x32->64 bit integer products of Philox and
// FNV use intrinsics (compilers do not find them reliably); without x86 SIMD the same code runs
// on one lane. Every draw keeps its index in the body's own Philox stream, so a batch never
// changes a result.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace bhgen::detail {

// 64-bit vector multiply in the checksum: one fast instruction on Zen 4/5, but slower than the 32-bit
// products on Intel (three micro-operations, latency 15; measured on Cascade Lake)
#if defined(__AVX512DQ__) && (defined(__znver4__) || defined(__znver5__))
#define BHGEN_MUL64 1
#endif
constexpr int BATCH = 64;                  // bodies per batch (draw table stays in L1)
#ifndef BHGEN_FIRST_BLOCKS
#define BHGEN_FIRST_BLOCKS 10              // Philox blocks drawn for every body before the retry (speed only)
#endif
constexpr std::uint64_t CHUNK = 2048;      // bodies generated before their moments are summed (fits L2)

// Integer lanes of 64 bits. mul32 multiplies the low halves of the lanes to 64 bits and
// ignores the high halves; high moves the high halves down (what it leaves above is undefined).
#if defined(__AVX512F__)
using Lanes = __m512i;
constexpr int LANES = 8;
inline Lanes load(const void* p) { return _mm512_loadu_si512(p); }
inline void store(void* p, Lanes a) { _mm512_storeu_si512(p, a); }
inline Lanes all(std::uint64_t v) { return _mm512_set1_epi64(static_cast<long long>(v)); }
inline Lanes mul32(Lanes a, Lanes b) { return _mm512_mul_epu32(a, b); }
inline Lanes add64(Lanes a, Lanes b) { return _mm512_add_epi64(a, b); }
inline Lanes bxor(Lanes a, Lanes b) { return _mm512_xor_si512(a, b); }
inline Lanes band(Lanes a, Lanes b) { return _mm512_and_si512(a, b); }
inline Lanes bor(Lanes a, Lanes b) { return _mm512_or_si512(a, b); }
inline Lanes high(Lanes a) { return _mm512_shuffle_epi32(a, (_MM_PERM_ENUM)0xF5); }
template<int N> inline Lanes shr(Lanes a) { return _mm512_srli_epi64(a, N); }
template<int N> inline Lanes shl(Lanes a) { return _mm512_slli_epi64(a, N); }
// the doubles p[0], p[7], p[14], ... as integer lanes
inline Lanes gather7(const double* p) {
    return _mm512_i64gather_epi64(_mm512_setr_epi64(0, 7, 14, 21, 28, 35, 42, 49), p, 8);
}
// (h >> 5) 2^-27 + (l >> 6) 2^-53 for the low halves h, l of the lanes. The masked bits are placed in the
// mantissa of 2^20 (unit 2^-32) and of 2^-7 (unit 2^-59); one constant removes both offsets. Every step is exact.
inline void uniform(double* o, Lanes h, Lanes l) {
    const Lanes a = bor(band(h, all(0xffffffe0u)), all(0x4130000000000000ull));
    const Lanes b = bor(band(l, all(0xffffffc0u)), all(0x3f80000000000000ull));
    const __m512d offset = _mm512_set1_pd(1048576.0078125);          // 2^20 + 2^-7
    _mm512_storeu_pd(o, _mm512_add_pd(_mm512_sub_pd(_mm512_castsi512_pd(a), offset), _mm512_castsi512_pd(b)));
}
#elif defined(__AVX2__)
using Lanes = __m256i;
constexpr int LANES = 4;
inline Lanes load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
inline void store(void* p, Lanes a) { _mm256_storeu_si256(static_cast<__m256i*>(p), a); }
inline Lanes all(std::uint64_t v) { return _mm256_set1_epi64x(static_cast<long long>(v)); }
inline Lanes mul32(Lanes a, Lanes b) { return _mm256_mul_epu32(a, b); }
inline Lanes add64(Lanes a, Lanes b) { return _mm256_add_epi64(a, b); }
inline Lanes bxor(Lanes a, Lanes b) { return _mm256_xor_si256(a, b); }
inline Lanes band(Lanes a, Lanes b) { return _mm256_and_si256(a, b); }
inline Lanes bor(Lanes a, Lanes b) { return _mm256_or_si256(a, b); }
inline Lanes high(Lanes a) { return _mm256_shuffle_epi32(a, 0xF5); }
template<int N> inline Lanes shr(Lanes a) { return _mm256_srli_epi64(a, N); }
template<int N> inline Lanes shl(Lanes a) { return _mm256_slli_epi64(a, N); }
inline Lanes gather7(const double* p) {
    return _mm256_castpd_si256(_mm256_setr_pd(p[0], p[7], p[14], p[21]));
}
// (h >> 5) 2^-27 + (l >> 6) 2^-53 for the low halves h, l of the lanes. The masked bits are placed in the
// mantissa of 2^20 (unit 2^-32) and of 2^-7 (unit 2^-59); one constant removes both offsets. Every step is exact.
inline void uniform(double* o, Lanes h, Lanes l) {
    const Lanes a = bor(band(h, all(0xffffffe0u)), all(0x4130000000000000ull));
    const Lanes b = bor(band(l, all(0xffffffc0u)), all(0x3f80000000000000ull));
    const __m256d offset = _mm256_set1_pd(1048576.0078125);          // 2^20 + 2^-7
    _mm256_storeu_pd(o, _mm256_add_pd(_mm256_sub_pd(_mm256_castsi256_pd(a), offset), _mm256_castsi256_pd(b)));
}
#elif defined(__SSE2__)
using Lanes = __m128i;
constexpr int LANES = 2;
inline Lanes load(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
inline void store(void* p, Lanes a) { _mm_storeu_si128(static_cast<__m128i*>(p), a); }
inline Lanes all(std::uint64_t v) { return _mm_set1_epi64x(static_cast<long long>(v)); }
inline Lanes mul32(Lanes a, Lanes b) { return _mm_mul_epu32(a, b); }
inline Lanes add64(Lanes a, Lanes b) { return _mm_add_epi64(a, b); }
inline Lanes bxor(Lanes a, Lanes b) { return _mm_xor_si128(a, b); }
inline Lanes band(Lanes a, Lanes b) { return _mm_and_si128(a, b); }
inline Lanes bor(Lanes a, Lanes b) { return _mm_or_si128(a, b); }
inline Lanes high(Lanes a) { return _mm_shuffle_epi32(a, 0xF5); }
template<int N> inline Lanes shr(Lanes a) { return _mm_srli_epi64(a, N); }
template<int N> inline Lanes shl(Lanes a) { return _mm_slli_epi64(a, N); }
inline Lanes gather7(const double* p) { return _mm_castpd_si128(_mm_setr_pd(p[0], p[7])); }
// (h >> 5) 2^-27 + (l >> 6) 2^-53 for the low halves h, l of the lanes. The masked bits are placed in the
// mantissa of 2^20 (unit 2^-32) and of 2^-7 (unit 2^-59); one constant removes both offsets. Every step is exact.
inline void uniform(double* o, Lanes h, Lanes l) {
    const Lanes a = bor(band(h, all(0xffffffe0u)), all(0x4130000000000000ull));
    const Lanes b = bor(band(l, all(0xffffffc0u)), all(0x3f80000000000000ull));
    const __m128d offset = _mm_set1_pd(1048576.0078125);          // 2^20 + 2^-7
    _mm_storeu_pd(o, _mm_add_pd(_mm_sub_pd(_mm_castsi128_pd(a), offset), _mm_castsi128_pd(b)));
}
#else
using Lanes = std::uint64_t;
constexpr int LANES = 1;
inline Lanes load(const void* p) { Lanes a; std::memcpy(&a, p, 8); return a; }
inline void store(void* p, Lanes a) { std::memcpy(p, &a, 8); }
inline Lanes all(std::uint64_t v) { return v; }
inline Lanes mul32(Lanes a, Lanes b) { return std::uint64_t(std::uint32_t(a)) * std::uint32_t(b); }
inline Lanes add64(Lanes a, Lanes b) { return a + b; }
inline Lanes bxor(Lanes a, Lanes b) { return a ^ b; }
inline Lanes band(Lanes a, Lanes b) { return a & b; }
inline Lanes high(Lanes a) { return a >> 32; }
template<int N> inline Lanes shr(Lanes a) { return a >> N; }
template<int N> inline Lanes shl(Lanes a) { return a << N; }
inline Lanes gather7(const double* p) { return load(p); }
inline void uniform(double* o, Lanes h, Lanes l) {
    *o = (double(std::uint32_t(h) >> 5) * 67108864.0 + double(std::uint32_t(l) >> 6)) * (1.0 / 9007199254740992.0);
}
#endif
static_assert(BATCH % LANES == 0, "a batch is a whole number of vectors");

#ifndef BHGEN_FLIGHT
#define BHGEN_FLIGHT (LANES == 8 ? 4 : 2)  // Philox blocks computed side by side (speed only, hides the multiply latency)
#endif

// Uniforms of BLOCKS Philox blocks for BATCH ids: u[d][b] is draw d of stream (seed, id[b], tag).
template<int BLOCKS>
inline void uniforms(std::uint64_t seed, const std::uint64_t* id, std::uint32_t tag, double (*u)[BATCH]) {
    constexpr int G = BHGEN_FLIGHT;
    const Lanes M0 = all(0xD2511F53u), M1 = all(0xCD9E8D57u);
    Lanes key0[10], key1[10];
    for (std::uint32_t r = 0; r < 10; ++r) {
        key0[r] = all(std::uint32_t(seed) + r * 0x9E3779B9u);
        key1[r] = all(std::uint32_t(seed >> 32) + r * 0xBB67AE85u);
    }
    for (int b = 0; b < BATCH; b += LANES) {
        // Counters live in the low halves of the lanes, the high halves are never read. The blocks of a body
        // differ only in counter word 2 = k: round 0 and half of round 1 are the same for all of them.
        const Lanes ids = load(id + b), word1 = bxor(high(ids), key0[0]);
        const Lanes a = mul32(ids, M0), c = mul32(bxor(bxor(high(a), all(tag)), key1[0]), M1);
        const Lanes even = bxor(high(c), key0[1]), odd = bxor(a, key1[1]);
        for (int k = 0; k < BLOCKS; k += G) {
            const int w = std::min(G, BLOCKS - k);
            Lanes c0[G], c1[G], c2[G], c3[G];
            for (int g = 0; g < G; ++g) {
                const std::uint64_t p = std::uint64_t(k + g) * 0xCD9E8D57u;
                const Lanes q = mul32(bxor(word1, all(p >> 32)), M0);
                c0[g] = bxor(even, all(p)); c1[g] = c; c2[g] = bxor(high(q), odd); c3[g] = q;
            }
            for (int round = 2; round < 10; ++round)
                for (int g = 0; g < G; ++g) {
                    const Lanes p0 = mul32(c0[g], M0), p1 = mul32(c2[g], M1);
                    c0[g] = bxor(bxor(high(p1), c1[g]), key0[round]); c1[g] = p1;
                    c2[g] = bxor(bxor(high(p0), c3[g]), key1[round]); c3[g] = p0;
                }
            for (int g = 0; g < w; ++g) {
                uniform(u[2 * (k + g)] + b, c0[g], c1[g]);
                uniform(u[2 * (k + g) + 1] + b, c2[g], c3[g]);
            }
        }
    }
}

// Rejection loops on a batch. `pos[b]` is the next draw of body b, DRAWS the table size.
// A body that would need a draw outside the table gets pos = LOST and is redone elsewhere.
constexpr int LOST = 1 << 20;

// Marsaglia direction, accepted (u, v, S) per body
template<int DRAWS>
inline void directions(const double (*t)[BATCH], int* pos, double* x, double* y, double* s) {
    const double* flat = t[0];
    alignas(64) int list[BATCH]; int n = 0;
    for (int b = 0; b < BATCH; ++b) {
        const int p = std::min(pos[b], DRAWS - 2) * BATCH + b;
        const double a = 2.0 * flat[p] - 1.0, c = 2.0 * flat[p + BATCH] - 1.0;
        x[b] = a; y[b] = c; s[b] = a * a + c * c;
    }
    for (int b = 0; b < BATCH; ++b) {
        const bool in = pos[b] <= DRAWS - 2, ok = (s[b] < 1.0) & (s[b] != 0.0);
        pos[b] = in ? pos[b] + 2 : LOST;
        list[n] = b; n += in & !ok;
    }
    for (int i = 0; i < n; ++i) {
        const int b = list[i];
        for (;;) {
            if (pos[b] > DRAWS - 2) { pos[b] = LOST; break; }
            const double a = 2.0 * t[pos[b]][b] - 1.0, c = 2.0 * t[pos[b] + 1][b] - 1.0, r = a * a + c * c;
            pos[b] += 2;
            if (r < 1.0 && r != 0.0) { x[b] = a; y[b] = c; s[b] = r; break; }
        }
    }
}

// Aarseth-Henon-Wielen speed fraction q
template<int DRAWS>
inline void speeds(const double (*t)[BATCH], int* pos, double* q) {
    const double* flat = t[0];
    alignas(64) int list[BATCH]; alignas(64) double cand[BATCH], g[BATCH], z[BATCH];
    int n = 0;
    for (int b = 0; b < BATCH; ++b) { list[n] = b; n += pos[b] <= DRAWS - 2; if (pos[b] > DRAWS - 2) pos[b] = LOST; }
    while (n > 0) {
        for (int i = 0; i < n; ++i) {
            const int p = pos[list[i]] * BATCH + list[i];
            const double c = flat[p], v = 1.0 - c * c;
            cand[i] = c; g[i] = c * c * (v * v * v * std::sqrt(v)); z[i] = 0.1 * flat[p + BATCH];
        }
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const int b = list[i];
            const bool ok = z[i] <= g[i], more = pos[b] + 2 <= DRAWS - 2;
            q[b] = cand[i];
            pos[b] = (ok || more) ? pos[b] + 2 : LOST;
            list[m] = b; m += !ok & more;
        }
        n = m;
    }
}

struct PlummerShape { double a, tcut, GM, mass; std::uint32_t tag; };

// One batch; body b < w goes to out + 7 * (id[b] - base). All BATCH ids are computed (constant loop
// lengths are much faster), so id[] is always full. Ids that ran out of draws are
// returned in lost[] (count returned) and have no output.
template<int BLOCKS>
inline int plummer_batch(const PlummerShape& s, std::uint64_t seed, const std::uint64_t* id, int w,
                         std::uint64_t base, double* out, std::uint64_t* lost) {
    constexpr int DRAWS = 2 * BLOCKS;
    alignas(64) double t[DRAWS][BATCH];
    alignas(64) double r[BATCH], q[BATCH], x[BATCH], y[BATCH], S[BATCH], f[BATCH], o[6][BATCH];
    alignas(64) int pos[BATCH];
    uniforms<BLOCKS>(seed, id, s.tag, t);
    for (int b = 0; b < BATCH; ++b) {
        const double m = std::max(t[0][b], std::max(t[1][b], t[2][b]));
        pos[b] = m < s.tcut ? 3 : LOST;        // a rejected radius restarts the draw order: redo
        r[b] = s.a * m / std::sqrt(1.0 - m * m);
    }
    directions<DRAWS>(t, pos, x, y, S);
    for (int b = 0; b < BATCH; ++b) {
        const double h = 2.0 * std::sqrt(1.0 - S[b]);
        o[0][b] = (x[b] * h) * r[b]; o[1][b] = (y[b] * h) * r[b]; o[2][b] = (1.0 - 2.0 * S[b]) * r[b];
    }
    speeds<DRAWS>(t, pos, q);
    directions<DRAWS>(t, pos, x, y, S);
    for (int b = 0; b < BATCH; ++b) {
        const double potential = s.GM / std::sqrt(r[b] * r[b] + s.a * s.a);
        f[b] = q[b] * std::sqrt(2.0 * potential);
        const double h = 2.0 * std::sqrt(1.0 - S[b]);
        o[3][b] = (x[b] * h) * f[b]; o[4][b] = (y[b] * h) * f[b]; o[5][b] = (1.0 - 2.0 * S[b]) * f[b];
    }
    int nl = 0;
    for (int b = 0; b < w; ++b) {
        if (pos[b] == LOST) { lost[nl++] = id[b]; continue; }
        double* p = out + 7 * (id[b] - base);
        for (int k = 0; k < 6; ++k) p[k] = o[k][b];
        p[6] = s.mass;
    }
    return nl;
}

// ids [lo, hi) of one system, hi - lo <= CHUNK; Scalar(id, out) is the defining kernel
template<class Scalar>
inline void plummer_chunk(const PlummerShape& s, std::uint64_t seed, std::uint64_t lo, std::uint64_t hi, double* out, Scalar&& scalar) {
    std::uint64_t id[BATCH]; int nr = 0;
    const std::unique_ptr<std::uint64_t[]> redo(new std::uint64_t[CHUNK + BATCH]);   // not on the stack: see generate_local
    for (std::uint64_t i = lo; i < hi; i += BATCH) {
        const int w = int(std::min<std::uint64_t>(BATCH, hi - i));
        for (int b = 0; b < BATCH; ++b) id[b] = i + std::uint64_t(b);
        nr += plummer_batch<BHGEN_FIRST_BLOCKS>(s, seed, id, w, lo, out, redo.get() + nr);
    }
    std::uint64_t last[BATCH];
    for (int i = 0; i < nr; i += BATCH) {
        const int w = std::min(BATCH, nr - i);
        if (w < 8) { for (int b = 0; b < w; ++b) scalar(redo[i + b], out + 7 * (redo[i + b] - lo)); continue; }
        for (int b = w; b < BATCH; ++b) redo[i + b] = redo[i];
        const int nl = plummer_batch<16>(s, seed, redo.get() + i, w, lo, out, last);
        for (int b = 0; b < nl; ++b) scalar(last[b], out + 7 * (last[b] - lo));
    }
}

// FNV-1a over the 56 bytes of w <= BATCH bodies, several bodies in flight (little endian)
inline std::uint64_t checksum_batch(const double* buf, std::uint64_t first, int w) {
    alignas(64) std::uint64_t h[BATCH], v[7][BATCH];
    // Transpose with vector-sized stores: element-wise stores would stall the vector loads below.
    double pad[7 * BATCH];
    if (w < BATCH) {
        std::memcpy(pad, buf, 56 * std::size_t(w));
        std::memset(pad + 7 * w, 0, 56 * std::size_t(BATCH - w));
        buf = pad;
    }
    for (int k = 0; k < 7; ++k) for (int b = 0; b < BATCH; b += LANES) store(v[k] + b, gather7(buf + 7 * b + k));
    for (int b = 0; b < BATCH; ++b) h[b] = 1469598103934665603ull ^ ((first + std::uint64_t(b)) * 0x9E3779B97F4A7C15ull);
#if defined(BHGEN_MUL64)
    constexpr int G = 8;                               // vectors in flight (hides the multiply latency)
    const Lanes low = all(0xffu), prime = all(1099511628211ull);
#else
    constexpr int G = 4 * LANES <= BATCH ? 4 : 1;
    const Lanes low = all(0xffu), prime = all(0x1b3u);
#endif
    for (int b = 0; b < BATCH; b += G * LANES) {
        Lanes x[G];
        for (int g = 0; g < G; ++g) x[g] = load(h + b + g * LANES);
        for (int k = 0; k < 7; ++k) {
            Lanes word[G];
            for (int g = 0; g < G; ++g) word[g] = load(v[k] + b + g * LANES);
            for (int byte = 0; byte < 8; ++byte)
                for (int g = 0; g < G; ++g) {          // * 1099511628211 = * (2^40 + 0x1b3)
                    const Lanes z = bxor(x[g], band(word[g], low));
                    word[g] = shr<8>(word[g]);
#if defined(BHGEN_MUL64)
                    x[g] = _mm512_mullo_epi64(z, prime);
#else
                    x[g] = add64(shl<40>(z), add64(mul32(z, prime), shl<32>(mul32(high(z), prime))));
#endif
                }
        }
        for (int g = 0; g < G; ++g) store(h + b + g * LANES, x[g]);
    }
    std::uint64_t sum = 0;
    for (int b = 0; b < w; ++b) sum += h[b];
    return sum;
}

}  // namespace bhgen::detail
