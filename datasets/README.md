# Benchmark inputs V, S and E

A `.sys` file is a few hundred bytes. It declares the bodies and their checksum; libbhgen generates them in
parallel, identically for every process count. No body data is stored.

| group | files | purpose | bodies | libbhgen |
|---|---|---|---|---|
| V | `V-plummer2-{100k,131072}.sys` | verification against a direct sum | 100,000 / 131,072 | >= 2.1 |
| S | `S-plummer2-N.sys` | strong and weak scaling: two Plummer spheres at t = 0 | 1M ... 1024M | >= 2.1 |
| E | `E-threedisk-{4myr,5myr}-N.sys` | scaling on evolved structure: three discs, statistical model | 1M ... 1024M | >= 2.3 |

N = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 million (1M = 1,000,000). E files need the `.model` file of the
same epoch next to them.

**Sizes are a proposal** until the pilot on Otus: strong scaling 512M, weak scaling 64M per node (64M ... 1024M
for 1 ... 16 nodes).

**Memory** for the generated records: 56 bytes per body (64M: 3.6 GB, 512M: 29 GB, 1024M: 57 GB, summed over
all processes), without the tree.

**Units and G.** S: AU, days, kg. E: pc, years, solar masses. Every code must take G from the file
(`bhgen_G`). Open: S declares G_SI = 6.67440e-11, E uses 6.67430e-11 (relative difference 1.5e-5). Changing S
would change all S and V checksums.

Time step, softening and theta are not part of the files.

## Use

```bash
bhgen_tool S-plummer2-64m.sys info
bhgen_tool S-plummer2-64m.sys checksum
```

`make_datasets.sh /path/to/bhgen_tool [OUT]` writes all files again, including the checksums.

## Checked (24.12.2026)

- Generated with libbhgen 2.4. A separate build from the released sources on another CPU type gives the same
  checksums for V, and for S and E at 1M, 16M and 64M.
- Input on two nodes (S 1M and 16M, E 1M) accepted by ItoyoriFBC, PaRSEC DTD, TTG, Julia/Dagger and `bhgen.jl`.
- Not checked: the files above 64M in a second build, the files above 16M inside the runtime codes, forces.
