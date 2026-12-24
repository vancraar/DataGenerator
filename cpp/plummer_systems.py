#!/usr/bin/env python3
"""Resolve a Plummer JSON config (generate_plummer_data.py format) into the flat
systems file read by bhgen_tool / the C++ header.

Orbits and system order are resolved by the existing Python code, so the system
centres are exactly those of generate_plummer_data.py. All floats are written as
hex floats, so C++ reads the same bits.

Format (one item per line, '#' starts a comment; libbhgen >= 2.1 parses it strictly):
    format bhgen-plummer-2         generator format (defines the bytes)
    n <N>                          number of bodies (= sum over the systems)
    checksum <16 hex digits>       expected bhgen checksum of the whole data set
    G <hexfloat>
    seed <int>
    system <first_id> <n> <total_mass> <scale_radius> <cutoff|0> px py pz vx vy vz <com 0|1> <mom 0|1>
Files of libbhgen 2.0 lack the first three lines; 2.1 still reads them (with a warning at verify),
and 2.0 ignores the new lines (it skipped unknown tags), so the bytes do not depend on them.

The checksum is computed with the bhgen tool (`make tools`; --tool, default ./bhgen_tool next to this
script). It generates the whole data set in one process with bounded memory (about 0.3 us per body and
core, OpenMP): fine up to a few 1e9 bodies on one node. --checksum HEX takes a value computed
elsewhere (e.g. with bhgen_mpi on a cluster), --no-checksum leaves the line out.

    plummer_systems.py CONFIG.json -o X.sys [--total N] [--tool PATH | --checksum HEX | --no-checksum]
    plummer_systems.py --stamp X.sys [--tool PATH | --checksum HEX]   add/replace the 2.1 header lines
                                                                       of an existing file in place;
                                                                       G, seed and systems stay byte-equal
--total N rescales the particle counts to N (ratios kept).
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import generate_plummer_data as gp  # noqa: E402


FORMAT = "bhgen-plummer-2"
HEADER_TAGS = ("format", "n", "checksum")


def default_tool():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bhgen_tool")


def tool_checksum(tool, path):
    """Checksum of the whole data set by `bhgen_tool PATH checksum` (first line of its output)."""
    if not os.access(tool, os.X_OK):
        sys.exit(f"bhgen tool {tool} not found: run `make tools`, pass --tool, --checksum HEX or --no-checksum")
    out = subprocess.run([tool, path, "checksum"], capture_output=True, text=True)
    if out.returncode != 0:  # includes a mismatch with a checksum line already in the file
        sys.exit(f"{tool} failed ({out.returncode}): {out.stderr.strip()}")
    h = out.stdout.split()[0]
    if not re.fullmatch(r"[0-9a-f]{16}", h):
        sys.exit(f"unexpected output of {tool}: {out.stdout!r}")
    return h


def check_hex(h):
    h = h.lower().removeprefix("0x")
    if not re.fullmatch(r"[0-9a-f]{16}", h):
        sys.exit(f"--checksum needs 16 hex digits, got {h!r}")
    return h


def body_lines(lines):
    """Lines without the 2.1 header lines (format/n/checksum)."""
    return [ln for ln in lines if ln.split("#", 1)[0].split()[:1] not in ([t] for t in HEADER_TAGS)]


def count_bodies(lines):
    n = 0
    for ln in lines:
        tok = ln.split("#", 1)[0].split()
        if tok and tok[0] == "system":
            n += int(tok[2])
    return n


def write_with_header(path, lines, checksum):
    """Header lines after the leading comment block, then the rest unchanged."""
    lines = body_lines(lines)
    k = 0
    while k < len(lines) and lines[k].lstrip().startswith("#"):
        k += 1
    head = [f"format {FORMAT}\n", f"n {count_bodies(lines)}\n"]
    if checksum:
        head.append(f"checksum {checksum}\n")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(lines[:k] + head + lines[k:])
    os.replace(tmp, path)


def stamp(args):
    with open(args.stamp) as f:
        lines = f.readlines()
    if args.checksum:
        h = check_hex(args.checksum)
    else:  # compute on the file without a (possibly wrong) checksum line
        write_with_header(args.stamp + ".nock", lines, None)
        try:
            h = tool_checksum(args.tool, args.stamp + ".nock")
        finally:
            os.remove(args.stamp + ".nock")
    write_with_header(args.stamp, lines, h)
    print(f"{args.stamp}: {count_bodies(lines)} bodies, checksum {h}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--output", "-o")
    ap.add_argument("--total", type=int, help="rescale particle counts to this total (ratios kept)")
    ap.add_argument("--tool", default=default_tool(), help="bhgen_tool used for the checksum")
    ap.add_argument("--checksum", help="expected checksum (16 hex digits) computed elsewhere")
    ap.add_argument("--no-checksum", action="store_true", help="write no checksum line")
    ap.add_argument("--stamp", metavar="SYS", help="add the 2.1 header lines to an existing file in place")
    args = ap.parse_args()
    if args.stamp:
        return stamp(args)
    if not args.config or not args.output:
        ap.error("CONFIG and --output are required (or --stamp FILE)")

    with open(args.config) as f:
        config = json.load(f)
    gp.validate_config(config, "unused")
    if args.total:
        counts = [s["particles"] for s in config["systems"]]
        tot = sum(counts)
        new = [c * args.total // tot for c in counts]
        new[0] += args.total - sum(new)
        for s, c in zip(config["systems"], new):
            s["particles"] = c

    systems = gp.create_systems(config)
    h = float.hex
    lines = [f"# from {os.path.basename(args.config)}\n", f"G {h(gp.G)}\n", f"seed {config['seed']}\n"]
    first = 0
    for s in systems:
        cutoff = s.cutoff_radius if s.cutoff_radius is not None else 0.0
        vals = [s.total_mass, s.scale_radius, cutoff, *s.position, *s.velocity]
        lines.append(f"system {first} {s.particles} " + " ".join(h(float(v)) for v in vals)
                     + f" {int(s.correct_center_of_mass)} {int(s.correct_momentum)}  # {s.name}\n")
        first += s.particles
    write_with_header(args.output, lines, None)
    ck = None
    if args.checksum:
        ck = check_hex(args.checksum)
    elif not args.no_checksum:
        ck = tool_checksum(args.tool, args.output)
    if ck:
        write_with_header(args.output, lines, ck)
    print(f"{args.output}: {len(systems)} systems, {first} bodies" + (f", checksum {ck}" if ck else ", no checksum"))


if __name__ == "__main__":
    main()
