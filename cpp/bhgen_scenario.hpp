// bhgen_scenario.hpp - generator format bhgen-scenario-1: unions of simple bodies-at-rest
// components, optionally with components that follow a prescribed closed path.
//
// Every state is a pure function of (seed, id, step). Any process can compute any body at any
// step without files, communication or the previous state. Only + - * / and sqrt are used.
//
//   format bhgen-scenario-1
//   n, checksum, G, seed          as in the other formats; the checksum is that of step 0
//   ball    <first_id> <n> <mass> <radius>                   px py pz  vx vy vz
//   dehnen  <first_id> <n> <mass> <a> <cutoff|0> <gamma>     px py pz  vx vy vz    gamma 0, 1 or 2
//   box     <first_id> <n> <mass> <edge x y z> <r00 r01 r02 r10 ... r22>  px py pz  vx vy vz   offset = r * (edge * (u - 1/2))
//   point   <first_id> <mass>                                px py pz  vx vy vz
//   move                          the component above follows the path (its px py pz are an offset)
//   site    x y z                 corner of the closed path, in order (at least 2 if used)
//   schedule <leg> <dwell>        steps from one site to the next, steps between position updates
//
// Path: with q = floor(step / dwell) * dwell the moving components are at the point that is
// reached after q steps on straight legs of `leg` steps. dwell = 1 is a steady drift,
// dwell = leg jumps from site to site. Both visit the sites at the same steps, so they have the
// same mean speed and differ only in how the load moves.
#pragma once
#include "bhgen_batch.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bhgen {

constexpr std::uint32_t STREAM_SCENARIO = 0x53434e31u;  // "SCN1"

struct Component {
    enum Kind { BALL, DEHNEN, POINT, BOX } kind;
    std::uint64_t first_id, n;
    double total_mass, scale, cutoff;
    int gamma;
    bool moving;
    double pos[3], vel[3];
    double box[12];                // BOX: edge lengths, then the rotation by rows
};

struct Scenario {
    std::vector<Component> components;
    std::vector<std::array<double, 3>> sites;
    std::uint64_t leg = 0, dwell = 0;
};

// Position of component c at a step
inline std::array<double, 3> component_center(const Scenario& s, const Component& c, std::uint64_t step) {
    std::array<double, 3> x{c.pos[0], c.pos[1], c.pos[2]};
    if (!c.moving) return x;
    const std::uint64_t q = step - step % s.dwell, m = s.sites.size();
    const auto& a = s.sites[std::size_t(q / s.leg % m)];
    const auto& b = s.sites[std::size_t((q / s.leg + 1) % m)];
    const double f = double(q % s.leg) / double(s.leg);
    for (std::size_t k = 0; k < 3; ++k) x[k] = (a[k] + f * (b[k] - a[k])) + c.pos[k];
    return x;
}

namespace detail {

struct ComponentShape { int kind, draws; double scale, tcut; const double* box; };   // draws: uniforms whose maximum is t

inline ComponentShape component_shape(const Component& c) {
    if (c.kind != Component::DEHNEN) return {c.kind, 3, c.scale, 1.0, c.box};
    return {c.kind, 3 - c.gamma, c.scale, c.cutoff > 0.0 ? c.cutoff / (c.cutoff + c.scale) : 1.0, c.box};
}

// Radius from three uniforms. The maximum of k uniforms has the distribution t^k:
// uniform ball M(r)/M = (r/R)^3, Dehnen (1993) M(r)/M = (r / (r + a))^(3 - gamma).
inline double component_radius(const ComponentShape& s, double t) {
    return s.kind == Component::DEHNEN ? s.scale * t / (1.0 - t) : s.scale * t;
}

// Uniform box: three uniforms, scaled by the edges and rotated
inline void box_offset(const double* q, double u0, double u1, double u2, double* o) {
    const double a = q[0] * (u0 - 0.5), b = q[1] * (u1 - 0.5), c = q[2] * (u2 - 0.5);
    for (int k = 0; k < 3; ++k) o[k] = (q[3 + 3 * k] * a + q[4 + 3 * k] * b) + q[5 + 3 * k] * c;
}

// Offset of a body from the centre of its component (defining scalar kernel)
template<class Stream>
inline void component_offset(const ComponentShape& s, std::uint64_t seed, std::uint64_t id, double* o) {
    Stream rng(seed, id, STREAM_SCENARIO);
    if (s.kind == Component::BOX) {
        const double u0 = rng.next(), u1 = rng.next(), u2 = rng.next();
        return box_offset(s.box, u0, u1, u2, o);
    }
    double t;
    do {
        const double r1 = rng.next(), r2 = rng.next(), r3 = rng.next();   // always three
        t = r1;
        if (s.draws > 1) t = std::max(t, r2);
        if (s.draws > 2) t = std::max(t, r3);
    } while (!(t < s.tcut));
    const double r = component_radius(s, t);
    double u, v, S;
    do {
        u = 2.0 * rng.next() - 1.0;
        v = 2.0 * rng.next() - 1.0;
        S = u * u + v * v;
    } while (!(S < 1.0) || S == 0.0);
    const double h = 2.0 * std::sqrt(1.0 - S);
    o[0] = (u * h) * r; o[1] = (v * h) * r; o[2] = (1.0 - 2.0 * S) * r;
}

// Offsets of w <= BATCH arbitrary ids of one component, same bytes as component_offset
template<class Stream>
inline void component_offsets(const ComponentShape& s, std::uint64_t seed, const std::uint64_t* ids, int w, double (*o)[BATCH]) {
    constexpr int BLOCKS = 5, DRAWS = 2 * BLOCKS;
    alignas(64) std::uint64_t id[BATCH];
    alignas(64) double t[DRAWS][BATCH], r[BATCH], x[BATCH], y[BATCH], S[BATCH];
    alignas(64) int pos[BATCH];
    for (int b = 0; b < BATCH; ++b) id[b] = ids[b < w ? b : 0];
    if (s.kind == Component::BOX) {
        uniforms<2>(seed, id, STREAM_SCENARIO, t);
        for (int b = 0; b < BATCH; ++b) {
            double p[3];
            box_offset(s.box, t[0][b], t[1][b], t[2][b], p);
            for (int k = 0; k < 3; ++k) o[k][b] = p[k];
        }
        return;
    }
    uniforms<BLOCKS>(seed, id, STREAM_SCENARIO, t);
    const bool two = s.draws > 1, three = s.draws > 2;
    for (int b = 0; b < BATCH; ++b) {
        const double m2 = two ? std::max(t[0][b], t[1][b]) : t[0][b], m = three ? std::max(m2, t[2][b]) : m2;
        pos[b] = m < s.tcut ? 3 : LOST;
        r[b] = m;
    }
    if (s.kind == Component::DEHNEN) for (int b = 0; b < BATCH; ++b) r[b] = s.scale * r[b] / (1.0 - r[b]);
    else for (int b = 0; b < BATCH; ++b) r[b] = s.scale * r[b];
    directions<DRAWS>(t, pos, x, y, S);
    for (int b = 0; b < BATCH; ++b) {
        const double h = 2.0 * std::sqrt(1.0 - S[b]);
        o[0][b] = (x[b] * h) * r[b]; o[1][b] = (y[b] * h) * r[b]; o[2][b] = (1.0 - 2.0 * S[b]) * r[b];
    }
    for (int b = 0; b < w; ++b) if (pos[b] == LOST) {
        double p[3];
        component_offset<Stream>(s, seed, id[b], p);
        for (int k = 0; k < 3; ++k) o[k][b] = p[k];
    }
}

}  // namespace detail
}  // namespace bhgen
