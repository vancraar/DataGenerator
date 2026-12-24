#pragma once

#include "bhgen_batch.hpp"
#include "bhgen_three_disk_normal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace bhgen::detail {

struct DiskCell {
    std::uint32_t cumulative;
    std::array<double, 6> center;
    std::array<std::array<double, 6>, 6> factor;
};

struct DiskPopulation {
    std::uint64_t first = 0, count = 0;  // Includes the central object.
    std::uint32_t fitted_stars = 0;
    double stellar_mass = 0, mass_amplitude = 0;
    std::array<double, 7> anchor{};      // x,y,z,vx,vy,vz,m
    std::vector<DiskCell> cells;
    std::vector<std::uint32_t> lookup;   // cell of every integer below fitted_stars
    std::vector<double> packed;          // per cell: center, then the factor by columns (7 x 8 doubles)
};

struct ThreeDisk {
    unsigned epoch = 0;
    std::array<DiskPopulation, 3> populations;
};

class DiskModelReader {
public:
    explicit DiskModelReader(const std::string& path) : in_(path, std::ios::binary), path_(path) {}
    void read(char* buffer, std::size_t n) {
        if (!in_.read(buffer, static_cast<std::streamsize>(n))) fail("cannot read model bytes");
    }
    template<class Integer>
    Integer integer() {
        std::array<char, sizeof(Integer)> bytes{};
        read(bytes.data(), bytes.size());
        Integer value = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i)
            value |= Integer(static_cast<unsigned char>(bytes[i])) << (8 * i);
        return value;
    }
    double real() {
        static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8,
                      "Three Disk requires binary64");
        const auto bits = integer<std::uint64_t>();
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) fail("non-finite model value");
        return value;
    }
    void end() {
        if (in_.peek() != std::char_traits<char>::eof() || in_.bad()) fail("unexpected model data");
    }
    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error(path_ + ": " + message);
    }
private:
    std::ifstream in_;
    std::string path_;
};

inline ThreeDisk read_three_disk(const std::string& path, std::uint64_t n) {
    DiskModelReader reader(path);
    char magic[8];
    reader.read(magic, sizeof(magic));
    if (std::memcmp(magic, "BH3D0001", sizeof(magic)) != 0) reader.fail("bad Three Disk model header");
    ThreeDisk result;
    result.epoch = reader.integer<std::uint32_t>();
    if (result.epoch != 4 && result.epoch != 5) reader.fail("invalid Three Disk epoch");

    std::uint64_t weights = 0;
    for (auto& pop : result.populations) {
        pop.fitted_stars = reader.integer<std::uint32_t>();
        const auto size = reader.integer<std::uint32_t>();
        if (pop.fitted_stars < 2 || pop.fitted_stars > (1u << 24) || !size || size > 65536 || size > pop.fitted_stars)
            reader.fail("invalid fitted population size");
        pop.stellar_mass = reader.real();
        pop.mass_amplitude = reader.real();
        for (auto& x : pop.anchor) x = reader.real();
        if (!(pop.stellar_mass > 0) || !(pop.anchor[6] > 0) || pop.mass_amplitude < 0 || pop.mass_amplitude >= 1)
            reader.fail("invalid population mass");
        pop.cells.resize(size);
        std::uint32_t previous = 0;
        for (auto& cell : pop.cells) {
            cell.cumulative = reader.integer<std::uint32_t>();
            if (cell.cumulative <= previous || cell.cumulative > pop.fitted_stars)
                reader.fail("invalid cell weights");
            previous = cell.cumulative;
            for (auto& x : cell.center) x = reader.real();
            for (auto& row : cell.factor)
                for (auto& x : row) x = reader.real();
        }
        if (previous != pop.fitted_stars) reader.fail("incomplete cell weights");
        weights += pop.fitted_stars - 1;
        pop.lookup.resize(pop.fitted_stars);
        pop.packed.assign(56 * pop.cells.size(), 0.0);
        std::uint32_t star = 0;
        for (std::size_t c = 0; c < pop.cells.size(); ++c) {
            for (; star < pop.cells[c].cumulative; ++star) pop.lookup[star] = std::uint32_t(c);
            for (std::size_t i = 0; i < 6; ++i) {
                pop.packed[56 * c + i] = pop.cells[c].center[i];
                for (std::size_t j = 0; j < 6; ++j) pop.packed[56 * c + 8 * (j + 1) + i] = pop.cells[c].factor[i][j];
            }
        }
    }
    reader.end();

    // Largest-remainder apportionment, identical quotas to the Python prototype.
    // Divide first to avoid overflowing the product for very large N.
    const std::uint64_t remaining = n - 6, quotient = remaining / weights, residue = remaining % weights;
    std::array<std::uint64_t, 3> remainders{};
    std::uint64_t allocated = 0;
    for (unsigned i = 0; i < result.populations.size(); ++i) {
        auto& pop = result.populations[i];
        const std::uint64_t weight = pop.fitted_stars - 1;
        pop.count = 2 + quotient * weight + residue * weight / weights;
        remainders[i] = (residue * weight) % weights;
        allocated += pop.count;
    }
    while (allocated < n) {
        const auto pos = std::max_element(remainders.begin(), remainders.end());
        ++result.populations[static_cast<std::size_t>(pos - remainders.begin())].count;
        *pos = 0;
        ++allocated;
    }
    std::uint64_t first = 0;
    for (auto& pop : result.populations) {
        pop.first = first;
        first += pop.count;
    }
    return result;
}

inline double disk_normal(double u) {
    const double bin = (u < .5 ? .5 - u : u - .5) * 1024;
    const auto i = static_cast<unsigned>(bin);
    const double value = i == 512 ? THREE_DISK_NORMAL[512] :
        THREE_DISK_NORMAL[i] + (bin - i) * (THREE_DISK_NORMAL[i + 1] - THREE_DISK_NORMAL[i]);
    return u < .5 ? -value : value;
}

// The stream type is bhgen's existing counter-based Stream.
template<class Stream>
inline void disk_body(const DiskPopulation& pop, std::uint64_t id, std::uint64_t seed,
                      unsigned epoch, unsigned population, double* output) {
    const std::uint64_t local = id - pop.first;
    if (local == 0) {
        std::copy(pop.anchor.begin(), pop.anchor.end(), output);
        return;
    }
    const std::uint64_t star = local - 1, count = pop.count - 1;
    const std::uint32_t tag = 0x54440000u | (epoch << 8) | population;
    Stream coordinates(seed, star, tag);
    const double selected = coordinates.next() * pop.fitted_stars;
    const auto cell = std::upper_bound(pop.cells.begin(), pop.cells.end(), selected,
        [](double value, const DiskCell& c) { return value < c.cumulative; });
    std::array<double, 6> normal{};
    for (auto& x : normal) x = disk_normal(coordinates.next());
    for (std::size_t i = 0; i < normal.size(); ++i) {
        double value = cell->center[i];
        for (std::size_t j = 0; j < normal.size(); ++j) value += cell->factor[i][j] * normal[j];
        output[i] = value + pop.anchor[i];
    }
    Stream masses(seed, star / 2, tag | 0x80);
    const double sign = (star % 2 == 0) ? 1.0 : -1.0;
    const double residual = (count % 2 == 1 && star + 1 == count) ? 0 : sign * (2 * masses.next() - 1);
    output[6] = (pop.stellar_mass / static_cast<double>(count)) * (1 + pop.mass_amplitude * residual);
}

// Interpolation table of disk_normal with the differences taken once
struct NormalTable {
    double value[513], step[513];
    NormalTable() {
        for (int i = 0; i <= 512; ++i) {
            value[i] = THREE_DISK_NORMAL[i];
            step[i] = i < 512 ? THREE_DISK_NORMAL[i + 1] - THREE_DISK_NORMAL[i] : 0.0;
        }
    }
};

// value = center + factor * normal, summed in the order of disk_body (columns j = 0..5)
inline void affine8(const double* cell, const double (*z)[BATCH], int b, double* value) {
#if defined(__GNUC__)
    typedef double Row __attribute__((vector_size(64)));
    Row sum, column;
    std::memcpy(&sum, cell, sizeof sum);
    for (int j = 0; j < 6; ++j) {
        std::memcpy(&column, cell + 8 * (j + 1), sizeof column);
        sum += column * z[j][b];
    }
    std::memcpy(value, &sum, sizeof sum);
#else
    for (int i = 0; i < 8; ++i) value[i] = cell[i];
    for (int j = 0; j < 6; ++j) for (int i = 0; i < 8; ++i) value[i] += cell[8 * (j + 1) + i] * z[j][b];
#endif
}

// Ids [lo, hi) of one population, hi - lo <= BATCH: the bytes of disk_body, batched.
// `selected < cumulative` with integer cumulative is `floor(selected) < cumulative`, hence the table.
inline void disk_batch(const DiskPopulation& pop, std::uint64_t lo, std::uint64_t hi, std::uint64_t seed,
                       unsigned epoch, unsigned population, double* out) {
    if (lo == pop.first) {
        std::copy(pop.anchor.begin(), pop.anchor.end(), out);
        ++lo; out += 7;
        if (lo == hi) return;
    }
    const int w = int(hi - lo);
    const std::uint64_t star0 = lo - pop.first - 1, count = pop.count - 1;
    const std::uint32_t tag = 0x54440000u | (epoch << 8) | population;
    static const NormalTable table;
    std::uint64_t id[BATCH];
    alignas(64) double u[8][BATCH], z[6][BATCH], pair[2][BATCH];
    for (int b = 0; b < BATCH; ++b) id[b] = star0 + std::uint64_t(b);
    uniforms<4>(seed, id, tag, u);
    for (int k = 0; k < 6; ++k) for (int b = 0; b < BATCH; ++b) {
        const double v = u[k + 1][b], bin = std::fabs(v - .5) * 1024;
        const int i = int(bin);
        const double value = table.value[i] + (bin - i) * table.step[i];
        z[k][b] = v < .5 ? -value : value;
    }
    const std::uint64_t pair0 = star0 / 2;           // two neighbours share one mass draw
    for (int b = 0; b < BATCH; ++b) id[b] = pair0 + std::uint64_t(b);
    uniforms<1>(seed, id, tag | 0x80, pair);
    const double mean = pop.stellar_mass / static_cast<double>(count);
    for (int b = 0; b < w; ++b) {
        const std::uint64_t star = star0 + std::uint64_t(b);
        const auto k = std::min(std::uint32_t(u[0][b] * pop.fitted_stars), pop.fitted_stars - 1);
        const double* cell = pop.packed.data() + 56 * std::size_t(pop.lookup[k]);
        double value[8];
        affine8(cell, z, b, value);
        for (int i = 0; i < 6; ++i) out[i] = value[i] + pop.anchor[i];
        const double sign = (star % 2 == 0) ? 1.0 : -1.0;
        const double residual = (count % 2 == 1 && star + 1 == count) ? 0 : sign * (2 * pair[0][star / 2 - pair0] - 1);
        out[6] = mean * (1 + pop.mass_amplitude * residual);
        out += 7;
    }
}

}  // namespace bhgen::detail
