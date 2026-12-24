// Batched kernels, scenarios, declared corrections and any-id access against the scalar kernels.
//   test_scenario PLUMMER.sys DISK4.sys DISK5.sys TMPDIR
//   test_scenario --annotated PLUMMER.sys WITH_CORRECTIONS.sys
#include "bhgen.hpp"
#include <cstring>
#include <numeric>
#include <random>
#include <pthread.h>
using namespace bhgen;
static int fails = 0;
static void check(bool ok, const std::string& what) { std::printf("  %-62s %s\n", what.c_str(), ok ? "ok" : "FAILED"); fails += !ok; }
static bool same(const double* a, const double* b, std::uint64_t n) { return !std::memcmp(a, b, 8 * std::size_t(n)); }
static std::vector<double> whole(const Dataset& d, int threads) {
    std::vector<double> b(7 * d.total); std::vector<Moments> m(d.blocks);
    generate_local(d, 0, d.total, b.data(), m.data(), threads); finalize(d, m.data(), 0, d.total, b.data(), threads);
    return b;
}
static std::uint64_t fnv(const double* buf, std::uint64_t lo, std::uint64_t hi) {   // definition of the checksum
    std::uint64_t sum = 0;
    for (std::uint64_t i = lo; i < hi; ++i) {
        std::uint64_t h = 1469598103934665603ull ^ (i * 0x9E3779B97F4A7C15ull);
        const auto* p = reinterpret_cast<const unsigned char*>(buf + 7 * (i - lo));
        for (int k = 0; k < 56; ++k) { h ^= p[k]; h *= 1099511628211ull; }
        sum += h;
    }
    return sum;
}
static Dataset scene(const std::string& dir, const std::string& name, const std::string& body) {
    const std::string path = dir + "/" + name + ".sys";
    { std::ofstream f(path); f << "format bhgen-scenario-1\nG 1\nseed 7\n" << body; }
    return read_dataset(path);
}
// any split into ranges, any thread count, shuffled ids: always the bytes of `ref`
static void partitions(const Dataset& d, const std::vector<double>& ref, const std::string& name, std::uint64_t step = 0) {
    std::mt19937_64 rng(5);
    bool ok = true;
    for (int parts : {1, 3, 7, 40}) {
        std::vector<std::uint64_t> cut{0, d.total};
        for (int i = 1; i < parts; ++i) cut.push_back(rng() % (d.total + 1));
        std::sort(cut.begin(), cut.end());
        std::vector<double> b(ref.size());
        std::vector<Moments> all;
        for (std::size_t r = 0; r + 1 < cut.size(); ++r) {
            const auto o = owned_blocks(d, cut[r], cut[r + 1]); std::vector<Moments> m(o.second - o.first);
            if (step) generate_step(d, step, cut[r], cut[r + 1], b.data() + 7 * cut[r], parts % 5 + 1);
            else generate_local(d, cut[r], cut[r + 1], b.data() + 7 * cut[r], m.data(), parts % 5 + 1);
            all.insert(all.end(), m.begin(), m.end());
        }
        for (std::size_t r = 0; !step && r + 1 < cut.size(); ++r) finalize(d, all.data(), cut[r], cut[r + 1], b.data() + 7 * cut[r]);
        ok = ok && same(b.data(), ref.data(), ref.size());
    }
    check(ok, name + ": 1/3/7/40 random ranges");
    std::vector<std::uint64_t> ids(d.total); std::iota(ids.begin(), ids.end(), 0); std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<double> b(ref.size());
    const bool got = generate_ids(d, ids.data(), d.total, step, b.data(), 3);
    if (d.blocks) { check(!got, name + ": ids refused without corrections"); return; }
    ok = got;
    for (std::uint64_t i = 0; i < d.total; ++i) ok = ok && same(&b[7 * i], &ref[7 * ids[i]], 7);
    check(ok, name + ": shuffled ids");
    ids[0] = d.total; check(!generate_ids(d, ids.data(), 1, step, b.data()), name + ": id outside refused");
}
static void refused(const std::string& dir, const std::string& name, const std::string& body) {
    try { scene(dir, "bad", body); check(false, "refuses " + name); } catch (const std::exception&) { check(true, "refuses " + name); }
}
// Task runtimes call with nthreads = 1 on small stacks (HPX: 64 KB). An overflow ends the program.
struct SmallStack { const Dataset* d; const std::vector<double>* ref; bool ok; };
static void* small_stack_run(void* p) {
    auto& t = *static_cast<SmallStack*>(p); const Dataset& d = *t.d;
    const std::uint64_t lo = d.total / 3 + 1, hi = d.total - d.total / 5;    // cuts blocks on both sides
    std::vector<double> buf(7 * d.total); std::vector<Moments> all(d.blocks);
    generate_local(d, 0, d.total, buf.data(), all.data(), 1);
    std::vector<Moments> part(d.blocks);
    generate_local(d, lo, hi, buf.data(), part.data(), 1); finalize(d, all.data(), lo, hi, buf.data(), 1);
    t.ok = same(buf.data(), t.ref->data() + 7 * lo, 7 * (hi - lo)) && checksum(buf.data(), lo, hi, 1) == fnv(buf.data(), lo, hi);
    generate_local(d, lo, hi, buf.data(), part.data(), 1);
    const std::uint64_t h = finalize_checksum(d, all.data(), lo, hi, buf.data(), 1);
    t.ok = t.ok && same(buf.data(), t.ref->data() + 7 * lo, 7 * (hi - lo)) && h == fnv(buf.data(), lo, hi);
    if (d.blocks == 0) {
        std::vector<std::uint64_t> ids(hi - lo); std::iota(ids.begin(), ids.end(), lo);
        generate_ids(d, ids.data(), ids.size(), 0, buf.data(), 1);
        t.ok = t.ok && same(buf.data(), t.ref->data() + 7 * lo, 7 * (hi - lo));
    }
    return nullptr;
}
static void small_stack(const Dataset& d, const std::vector<double>& ref, const std::string& name) {
    SmallStack t{&d, &ref, false}; pthread_attr_t a; pthread_t th;
    pthread_attr_init(&a);
    const bool started = !pthread_attr_setstacksize(&a, 64 * 1024) && !pthread_create(&th, &a, small_stack_run, &t);
    if (started) pthread_join(th, nullptr);
    pthread_attr_destroy(&a);
    check(started && t.ok, name + ": one thread with a 64 KB stack");
}

int main(int argc, char** argv) {
    if (argc == 4 && !std::strcmp(argv[1], "--annotated")) {
        const Dataset a = read_dataset(argv[2]), b = read_dataset(argv[3]);
        const auto ref = whole(a, 1);
        check(b.has_shift && b.blocks == 0, "corrections read, no reduction blocks");
        check(same(ref.data(), whole(b, 2).data(), ref.size()), "same bytes with declared corrections");
        partitions(b, ref, "declared corrections");
        small_stack(b, ref, "declared corrections");
        return fails != 0;
    }
    if (argc < 5) return 2;
    const std::string dir = argv[4];
    {   // uniforms: every lane, number of blocks, id and seed half against the scalar stream
        bool ok = true; std::uint64_t z = 1;
        auto next = [&] { z += 0x9E3779B97F4A7C15ull; std::uint64_t x = z; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
                          x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); };
        for (int r = 0; r < 200; ++r) {
            const std::uint64_t seed = next(); const auto tag = std::uint32_t(next());
            std::uint64_t id[detail::BATCH]; for (auto& i : id) i = r % 2 ? next() : next() >> 40;
            alignas(64) double u[32][detail::BATCH];
            auto equal = [&](int draws) {
                for (int b = 0; b < detail::BATCH; ++b) { Stream s(seed, id[b], tag); for (int k = 0; k < draws; ++k) ok = ok && u[k][b] == s.next(); }
            };
            detail::uniforms<1>(seed, id, tag, u); equal(2); detail::uniforms<2>(seed, id, tag, u); equal(4);
            detail::uniforms<4>(seed, id, tag, u); equal(8); detail::uniforms<7>(seed, id, tag, u); equal(14);
            detail::uniforms<BHGEN_FIRST_BLOCKS>(seed, id, tag, u); equal(2 * BHGEN_FIRST_BLOCKS); detail::uniforms<16>(seed, id, tag, u); equal(32);
        }
        check(ok, "uniforms: batched = scalar stream");
    }
    {   // Plummer: scalar definition, block sums in id order, then finalize
        const Dataset d = read_dataset(argv[1]);
        std::vector<double> ref(7 * d.total); std::vector<Moments> all(d.blocks);
        for (const auto& s : d.sys) for (std::uint64_t i = 0; i < s.n; ++i) {
            double* o = &ref[7 * (s.first_id + i)];
            plummer_local(s, d.G, d.seed, i, o); add_body(all[s.first_block + i / BLOCK], o);
        }
        finalize(d, all.data(), 0, d.total, ref.data(), 1);
        check(same(ref.data(), whole(d, 1).data(), ref.size()) && same(ref.data(), whole(d, 5).data(), ref.size()), "plummer: batched = scalar");
        partitions(d, ref, "plummer");
        for (int nt : {1, 5}) {     // correction and checksum in one pass, ranges that cross systems and batches
            std::vector<double> b(ref.size()); std::uint64_t h = 0; std::vector<Moments> m(d.blocks);
            generate_local(d, 0, d.total, b.data(), m.data(), nt);
            check(!std::memcmp(m.data(), all.data(), m.size() * sizeof(Moments)), "block sums = scalar sums in id order");
            const std::uint64_t cut[] = {0, 1, 777, d.total / 2 + 5, d.total};
            for (int r = 0; r < 4; ++r) h += finalize_checksum(d, all.data(), cut[r], cut[r + 1], &b[7 * cut[r]], nt);
            check(same(ref.data(), b.data(), ref.size()) && h == fnv(ref.data(), 0, d.total), "finalize_checksum = finalize, then checksum");
        }
        small_stack(d, ref, "plummer");
        bool ok = true;
        for (std::uint64_t n : {0, 1, 7, 63, 64, 65, 1000}) ok = ok && checksum(&ref[7 * 11], 11, 11 + n) == fnv(&ref[7 * 11], 11, 11 + n);
        check(ok && checksum(ref.data(), 0, d.total) == fnv(ref.data(), 0, d.total), "checksum: batched = FNV-1a definition");
    }
    for (int f : {2, 3}) {
        const Dataset d = read_dataset(argv[f]); std::vector<double> ref(7 * d.total);
        for (unsigned p = 0; p < 3; ++p) { const auto& q = d.three_disk.populations[p];
            for (std::uint64_t i = q.first; i < q.first + q.count; ++i) detail::disk_body<Stream>(q, i, d.seed, d.three_disk.epoch, p, &ref[7 * i]); }
        check(same(ref.data(), whole(d, 1).data(), ref.size()), "three disk: batched = scalar");
        partitions(d, ref, "three disk");
        small_stack(d, ref, "three disk");
    }
    {   // every component kind, moving and at rest
        const std::string body = "ball 0 30000 0.5 1 0 0 0 0 0 0\ndehnen 30000 9999 0.2 0.1 1 0 2 1 0 0 0 0.5\npoint 39999 0.1 2 1 0 0 0 0.5\n"
            "dehnen 40000 5000 0.1 0.1 0 1 0 0 0 0 0 0\ndehnen 45000 5001 0.05 0.1 2 2 0 0 0 0 0 0\nbox 50001 3000 0.05 1.6 0.8 0.02 0.8 0 0.6 0 1 0 -0.6 0 0.8 0 1 0 0 0 0\nball 53001 9999 0.05 0.1 0 0 0.25 0 0 0\nmove\n"
            "site 0.5 0 0\nsite 0 0.5 0\nsite -0.5 0 0\n";
        const Dataset drift = scene(dir, "drift", body + "schedule 12 1\n"), jump = scene(dir, "jump", body + "schedule 12 12\n");
        for (std::uint64_t step : {0, 5, 12, 40}) {
            std::vector<double> ref(7 * jump.total);
            for (const auto& c : drift.scenario.components) { const auto x = component_center(drift.scenario, c, step);
                for (std::uint64_t i = c.first_id; i < c.first_id + c.n; ++i) {
                    double o[3] = {0, 0, 0}, *p = &ref[7 * i];
                    if (c.kind != Component::POINT) detail::component_offset<Stream>(detail::component_shape(c), drift.seed, i, o);
                    for (std::size_t k = 0; k < 3; ++k) { p[k] = x[k] + o[k]; p[3 + k] = c.vel[k]; }
                    p[6] = c.total_mass / double(c.n);
                } }
            std::vector<double> b(ref.size()); generate_step(drift, step, 0, drift.total, b.data(), 3);
            check(same(b.data(), ref.data(), ref.size()), "scenario: batched = scalar, step " + std::to_string(step));
            partitions(drift, ref, "scenario step " + std::to_string(step), step);
            if (step == 0) small_stack(drift, ref, "scenario");
        }
        bool sites = true, hold = true, loop = true;
        const auto& c = drift.scenario.components.back();
        for (std::uint64_t e = 0; e < 200; ++e) {
            const auto a = component_center(drift.scenario, c, e), b = component_center(jump.scenario, c, e);
            if (e % 12 == 0) sites = sites && a == b;
            hold = hold && b == component_center(jump.scenario, c, e - e % 12);
            loop = loop && a == component_center(drift.scenario, c, e + 36);
        }
        check(sites, "drift and jump meet at every site"); check(hold, "jump holds its site for one dwell"); check(loop, "path closes");
        for (int g = 0; g <= 2; ++g) {   // enclosed mass against the analytic profile, 1M bodies, KS distance
            const Dataset d = scene(dir, "profile", "dehnen 0 1000000 1 2 0 " + std::to_string(g) + " 0 0 0 0 0 0\n");
            const auto b = whole(d, 4); std::vector<double> r(d.total);
            for (std::size_t i = 0; i < r.size(); ++i) r[i] = std::sqrt(b[7*i]*b[7*i] + b[7*i+1]*b[7*i+1] + b[7*i+2]*b[7*i+2]);
            std::sort(r.begin(), r.end()); double ks = 0;
            for (std::size_t i = 0; i < r.size(); ++i) ks = std::max(ks, std::fabs(std::pow(r[i] / (r[i] + 2), 3 - g) - (double(i) + .5) / double(r.size())));
            std::printf("    gamma %d: KS distance %.2e (1 %% limit 1.63e-3)\n", g, ks); check(ks < 1.63e-3, "Dehnen enclosed mass");
        }
    }
    {   // box: undo the rotation, then every coordinate is uniform along its edge
        const Dataset d = scene(dir, "profile", "box 0 1000000 1 1.6 0.8 0.02 0.8 0 0.6 0 1 0 -0.6 0 0.8 3 2 1 0 0 0\n");
        const auto b = whole(d, 4); const double* q = d.scenario.components[0].box; double worst = 0;
        for (std::size_t a = 0; a < 3; ++a) {
            std::vector<double> u(d.total);
            for (std::size_t i = 0; i < u.size(); ++i)
                u[i] = (q[3 + a] * (b[7*i] - 3) + q[6 + a] * (b[7*i+1] - 2) + q[9 + a] * (b[7*i+2] - 1)) / q[a] + .5;
            std::sort(u.begin(), u.end());
            for (std::size_t i = 0; i < u.size(); ++i) worst = std::max(worst, std::fabs(u[i] - (double(i) + .5) / double(u.size())));
        }
        std::printf("    box: largest KS distance %.2e\n", worst); check(worst < 1.63e-3, "box uniform along its rotated edges");
    }
    refused(dir, "a box with a sheared rotation", "box 0 9 1 1 1 1 1 0 0 0.1 1 0 0 0 1 0 0 0 0 0 0\n");
    refused(dir, "a box without thickness", "box 0 9 1 1 1 0 1 0 0 0 1 0 0 0 1 0 0 0 0 0 0\n");
    const std::string ball = "ball 0 100 1 1 0 0 0 0 0 0\n", path = "site 0 0 0\nsite 1 0 0\nschedule 3 1\n";
    refused(dir, "move without a path", ball + "move\n"); refused(dir, "path without move", ball + path);
    refused(dir, "schedule 0", ball + "move\nsite 0 0 0\nsite 1 0 0\nschedule 0 1\n"); refused(dir, "gamma 3", "dehnen 0 10 1 1 0 3 0 0 0 0 0 0\n");
    refused(dir, "a system line", ball + "system 100 5 1 1 0 0 0 0 0 0 0 0 0\n"); refused(dir, "wrong n", "n 99\n" + ball);
    refused(dir, "gap in ids", ball + "ball 101 5 1 1 0 0 0 0 0 0\n"); refused(dir, "infinite radius", "ball 0 9 1 inf 0 0 0 0 0 0\n");
    refused(dir, "stray correction", ball + "correction 0 0 0 0 0 0\n"); refused(dir, "late move", ball + path + "move\n");
    std::printf(fails ? "%d FAILED\n" : "test_scenario: all passed\n", fails);
    return fails != 0;
}
