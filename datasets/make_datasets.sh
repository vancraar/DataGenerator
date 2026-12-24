#!/usr/bin/env bash
# Write the .sys files of the benchmark inputs V, S and E with their checksums.
#   make_datasets.sh TOOL [OUT]     TOOL = bhgen_tool of libbhgen >= 2.3, OUT = output directory (default: here)
# Needs python3 (plummer_systems.py) and about 60 GB of memory for the 1G files.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tool=$(realpath "$1")
out=${2:-$here}
cpp=$here/../cpp
mkdir -p "$out"

M=1000000
S_SIZES="$M $((2*M)) $((4*M)) $((8*M)) $((16*M)) $((32*M)) $((64*M)) $((128*M)) $((256*M)) $((512*M)) $((1024*M))"

name() { # 100000 -> 100k, 131072 -> 131072, 64000000 -> 64m
    if (($1 % M == 0)); then echo "$(($1 / M))m"; elif (($1 % 1000 == 0)); then echo "$(($1 / 1000))k"; else echo "$1"; fi
}

plummer() { # N FILE
    PYTHONDONTWRITEBYTECODE=1 python3 "$cpp/plummer_systems.py" "$here/../examples/plummer_two_galaxies.json" \
        -o "$2" --total "$1" --tool "$tool" >/dev/null
}

three_disk() { # EPOCH N FILE
    awk -v n="$2" '$1=="checksum"{next} $1=="n"{$0="n " n} {print}' "$cpp/models/$1-43200.sys" >"$3"
    local sum
    sum=$("$tool" "$3" checksum | awk 'NR==1{print $1}')
    [[ $sum =~ ^[0-9a-f]{16}$ ]] || { echo "no checksum for $3" >&2; exit 1; }
    sed -i "/^n $2\$/a checksum $sum" "$3"
}

cp "$cpp/models/4myr.model" "$cpp/models/5myr.model" "$out/"
for n in 100000 131072; do plummer "$n" "$out/V-plummer2-$(name "$n").sys"; echo "V $n"; done
for n in $S_SIZES; do
    plummer "$n" "$out/S-plummer2-$(name "$n").sys"
    echo "S $n"
    for e in 4myr 5myr; do
        three_disk "$e" "$n" "$out/E-threedisk-$e-$(name "$n").sys"
        echo "E $e $n"
    done
done
