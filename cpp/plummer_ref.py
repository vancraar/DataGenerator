#!/usr/bin/env python3
"""Pure-Python reference of bhgen.hpp (same spec, slow): Philox4x32-10 stream per
body, block-wise moment sums, PEPC binary output. Used to check that the C++
header implements the spec bit for bit, and to test the statistics.

    plummer_ref.py SYSTEMS write OUT.bin       reference file
    plummer_ref.py kat                         Philox known-answer tests
    plummer_ref.py stats FILE.bin SYSTEMS      Plummer profile + virial ratio (small N)
"""
import math
import struct
import sys

MASK = 0xFFFFFFFF
BLOCK = 65536
STREAM_PLUMMER = 0x504C4D32


def philox4x32_10(c, k):
    c0, c1, c2, c3 = c
    k0, k1 = k
    for r in range(10):
        if r:
            k0 = (k0 + 0x9E3779B9) & MASK
            k1 = (k1 + 0xBB67AE85) & MASK
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & MASK, p1 & MASK, ((p0 >> 32) ^ c3 ^ k1) & MASK, p0 & MASK
    return c0, c1, c2, c3


class Stream:
    def __init__(self, seed, ident, tag):
        self.key = (seed & MASK, (seed >> 32) & MASK)
        self.ctr = [ident & MASK, (ident >> 32) & MASK, 0, tag]
        self.buf = None
        self.pos = 4

    def next(self):
        if self.pos >= 4:
            self.buf = philox4x32_10(self.ctr, self.key)
            self.ctr[2] += 1
            self.pos = 0
        a, b = self.buf[self.pos] >> 5, self.buf[self.pos + 1] >> 6
        self.pos += 2
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)


def read_systems(path):
    G, seed, systems = None, None, []
    for line in open(path):
        line = line.split("#")[0].split()
        if not line:
            continue
        if line[0] == "G":
            G = float.fromhex(line[1])
        elif line[0] == "seed":
            seed = int(line[1])
        elif line[0] == "system":
            first, n = int(line[1]), int(line[2])
            f = [float.fromhex(x) for x in line[3:12]]
            systems.append(dict(first=first, n=n, M=f[0], a=f[1], cut=f[2], pos=f[3:6], vel=f[6:9],
                                com=line[12] == "1", mom=line[13] == "1"))
    return G, seed, systems


def local(s, G, seed, i):
    """v2 sampler: only +, -, *, /, sqrt (see bhgen.hpp)."""
    rng = Stream(seed, s["first"] + i, STREAM_PLUMMER)
    a = s["a"]
    tcut = s["cut"] / math.sqrt(s["cut"] * s["cut"] + a * a) if s["cut"] > 0.0 else 1.0
    while True:
        r1 = rng.next(); r2 = rng.next(); r3 = rng.next()   # C++: max(r1, max(r2, r3)), all three drawn
        t = max(r1, max(r2, r3))
        if t < tcut:
            break
    radius = a * t / math.sqrt(1.0 - t * t)

    def direction(f):
        while True:
            u = 2.0 * rng.next() - 1.0
            v = 2.0 * rng.next() - 1.0
            S = u * u + v * v
            if S < 1.0 and S != 0.0:
                break
        h = 2.0 * math.sqrt(1.0 - S)
        return [(u * h) * f, (v * h) * f, (1.0 - 2.0 * S) * f]

    p = direction(radius)
    while True:
        q = rng.next()
        w = 1.0 - q * q
        g = q * q * (w * w * w * math.sqrt(w))
        if 0.1 * rng.next() <= g:
            break
    potential = G * s["M"] / math.sqrt(radius * radius + a * a)
    v = direction(q * math.sqrt(2.0 * potential))
    return p + v + [s["M"] / float(s["n"])]


def generate(path_sys, out):
    G, seed, systems = read_systems(path_sys)
    with open(out, "wb") as f:
        for s in systems:
            loc = [local(s, G, seed, i) for i in range(s["n"])]
            tot = [0.0] * 7
            for b0 in range(0, s["n"], BLOCK):
                m = [0.0] * 7
                for p in loc[b0:b0 + BLOCK]:
                    m[0] += p[6]
                    for d in range(6):
                        m[1 + d] += p[6] * p[d]
                for d in range(7):
                    tot[d] += m[d]
            inv = 1.0 / tot[0]
            dx = [tot[1 + d] * inv for d in range(3)] if s["com"] else [0.0] * 3
            dv = [tot[4 + d] * inv for d in range(3)] if s["mom"] else [0.0] * 3
            for p in loc:
                o = [s["pos"][d] + (p[d] - dx[d]) for d in range(3)] + \
                    [s["vel"][d] + (p[3 + d] - dv[d]) for d in range(3)] + [p[6]]
                f.write(struct.pack("<7d", *o))


def kat():
    # Random123 known-answer vectors for philox4x32-10
    ok = philox4x32_10((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    ok &= philox4x32_10((MASK,) * 4, (MASK, MASK)) == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    print("philox KAT", "ok" if ok else "FAILED")
    return ok


def stats(path_bin, path_sys):
    import numpy as np
    G, seed, systems = read_systems(path_sys)
    d = np.fromfile(path_bin, dtype="<f8").reshape(-1, 7)
    for s in systems:
        x = d[s["first"]:s["first"] + s["n"]]
        pos, vel, m = x[:, :3], x[:, 3:6], x[:, 6]
        c = (m[:, None] * pos).sum(0) / m.sum()
        r = np.sort(np.linalg.norm(pos - c, axis=1))
        a = s["a"]
        cdf = r ** 3 / (r * r + a * a) ** 1.5
        if s["cut"] > 0:
            cdf /= s["cut"] ** 3 / (s["cut"] ** 2 + a * a) ** 1.5
        emp = np.arange(1, len(r) + 1) / len(r)
        ks = np.max(np.abs(emp - cdf))
        vc = vel - (m[:, None] * vel).sum(0) / m.sum()
        T = 0.5 * (m * (vc ** 2).sum(1)).sum()
        U = 0.0
        for i0 in range(0, len(m), 2000):
            dd = pos[i0:i0 + 2000, None, :] - pos[None, :, :]
            rr = np.sqrt((dd ** 2).sum(2))
            idx = np.arange(i0, min(i0 + 2000, len(m)))
            rr[idx - i0, idx] = np.inf
            U += -0.5 * G * (m[i0:i0 + 2000, None] * m[None, :] / rr).sum()
        print(f"system first={s['first']} n={s['n']}: KS distance radial CDF {ks:.4f} "
              f"(1.36/sqrt(n) = {1.36 / math.sqrt(s['n']):.4f}), 2T/|U| = {2 * T / abs(U):.4f}, "
              f"|com| = {np.linalg.norm(c - np.array(s['pos'])):.3e}")


if __name__ == "__main__":
    if sys.argv[1] == "kat":
        sys.exit(0 if kat() else 1)
    if sys.argv[1] == "stats":
        stats(sys.argv[2], sys.argv[3])
    else:
        generate(sys.argv[1], sys.argv[3])
