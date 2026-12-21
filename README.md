# Memory and link exhaustion: code and measurements

This repository holds the code and the measurement records of the paper

> Luca Zanolini, Pascal Berrang, Wayne Tee and Davide Crapis. *Resource Accounting for AI Verification: A Model of
> Memory and Link Exhaustion.* arXiv:2612.25954, 2026. https://arxiv.org/abs/2612.25954

An auditor who wants evidence that a datacenter's GPUs do only what their operator declares can use two software-only
checks. Memory exhaustion times random challenges that an honest GPU answers by reading its own memory. Link exhaustion
fills the link into the GPU with data from the auditor. Both checks rely on time: an adversary that keeps part of the
memory somewhere slower, or rebuilds it when a challenge needs it, should answer late. The paper models both checks and
bounds their false positives and false negatives, given a lower bound on how long a correct answer takes and a model
of the delays. Section 6 and Appendix H of the paper test this premise on one server with H100 GPUs. This repository
holds those tests: the programs, the records of the runs, and a script that recomputes the measured numbers from the
records.

## Contents

| Folder | Contents |
|---|---|
| `code/measure-cost-law/` | The code that produced the records: the measurement programs (`mcl/`, Python with CUDA kernels), the C programs for the server's processors (`cpu/`), the outside auditor (`pi/`), the Slurm job scripts (`slurm/`) and the tests (`tests/`). It also holds the network-delay programs (`net/`), whose records are not included. |
| `data/` | The records of the runs behind the paper's numbers, one folder per run. |
| `analysis/` | Scripts that compute the paper's tables from the records. |
| `reproduce/` | `paper_numbers.py`, which recomputes the measured numbers of the paper from the records. |

The code in `code/measure-cost-law/` is the code we ran, in its original layout, prepared for publication. Its
comments were removed or shortened. Messages, help texts and a few descriptions that the programs write into their
records lost the internal references they carried; two of these strings are default values of the offline tool
`mcl.twoday`, the names of the record bundles it reads. The names of our cluster's partitions, nodes and paths became
settings that the user provides. In the tests, files, classes and methods were renamed, a few tests were adapted to
these changes, and tests of our working notes and tests that need our unpublished result folders were removed. The
logic of the measuring programs did not change.
`code/measure-cost-law/README.md` lists these changes with their counts.

The records were written between 29 November and 4 December 2026 by five successive versions of this code, and the
repository holds the last one. `data/VERSIONS.md` says which version wrote each record and how the earlier versions
differ. The records are reduced copies: logs, environment records and nonce ranges were left out, and large tables are
compressed. The scripts in `analysis/` and `reproduce/` were written for this repository. They read only `data/`, use
only Python's standard library, and recompute the paper's tables from the records. Six numbers, the counts of
recorded answers that we replayed against the reference, are read from tables we derived from the full records;
`reproduce/README.md` lists them.

SASH's rebuild benchmark (Table 2, last row) is SASH's own code, from their public repository.
`data/2026-12-03-sash-rebuild-benchmark/README.md` names the commit and the command. The checkout from which we built
SASH's container carried five patches of ours to other files of that repository (its prover, its verifier and its
scripts), which the benchmark does not import. Before and after the run, our job checked 27 files (the benchmark, its
encodings, its GPU code and the licence) against the commit and found them equal. That job script is not included.

## Quick start

To recompute the measured numbers of Section 6, Table 2 and Appendix H, run from the repository root:

```sh
python3 reproduce/paper_numbers.py
```

It needs Python 3.9 or later and nothing else. It prints one row per number, with the value printed in the paper, the
value computed from `data/`, and OK or MISMATCH. `reproduce/README.md` says how each number is computed.

To run the tests, none of which needs a GPU:

```sh
python3 -m unittest discover -s analysis
python3 -m unittest discover -s reproduce
cd code/measure-cost-law && python3 -m unittest discover -s tests
```

The tests of `code/measure-cost-law/` use a fake GPU module in place of a GPU. There are more than a thousand, they took
about an hour on our machine, and the run ends with `OK`.

To rerun a measurement on the GPU, you need an NVIDIA GPU with a driver that supports CUDA 12.6 or later, and Python 3.9 to 3.12.
`code/measure-cost-law/README.md` says how to set up the environment, how to check it with the smoke job, a short run of
the GPU programs on a small region, and how to run each measurement.
`data/README.md` gives, for each record folder, the command that reruns it and the hardware it needs.

All our runs used one server. On other hardware the times will differ, and so may the smallest share detected: both
depend on the speed of the GPU's memory, of its link to the host and of the processors.

## What the tests measure

A challenge is a random value from the auditor. The GPU answers it by running many chains of dependent reads over the
state in its memory: the lines read in one round give the addresses of the next round's reads. Our main challenge has
1,024 chains of 64 rounds, 64 reads per round and 64-byte lines, over a 60 GiB state.

Our adversaries are simulated. For a chosen share of the lines, the adversary reads them from somewhere slower than the
GPU's own memory: host memory read by the GPU, host memory gathered and copied to the GPU in batches by processor
threads, or the memory of a neighbouring GPU. Another adversary rebuilds the chosen lines from a cheap formula instead
of reading them. In these tests the state stays in the GPU's memory and no memory is freed, so they measure the time
that the slower route costs. A separate test answers the whole challenge on the server's processors, from host memory,
and compares its times with those of the GPU. In the link test, a stream
copies data from host memory into a ring on the GPU, and the adversary skips a share of its chunks and fetches the
skipped lines from host memory when a challenge reads them.

Three clocks time the answers. *Service time* is taken on the GPU, around the work, and leaves out the launch path.
*Response time* is taken by the host. The *outside auditor* runs on another machine and times the round trip of each
challenge. A share is *detected* when every answer at that share took longer than every honest answer on the same
clock.

## Results

Table 2 of the paper summarises the results. On our main challenge, timed by the GPU, an adversary that offloaded 1% of
the lines to host memory answered in a median time 8.2 times as long as the honest one. Timed by the outside auditor, the same adversary was 1.7 to 2.9 times as slow, and 1% was detected in 4 of 5
runs. An adversary that rebuilt lines from a cheap formula was detected only at some shares. In SASH's rebuild
benchmark, with SASH's encoding, marking each page for rebuilding with probability 1% made the answer 5.1 times as
long as with everything stored.

These results show what the adversaries we tried paid. They do not show that every adversary must pay as much. That
needs a lower bound that holds for every adversary, which the paper leaves open.

## Hardware

All runs used one server of the VCF Cluster of the Verifiable Compute Foundation, operated by Lucid Computing: eight
H100 SXM GPUs with 80 GB each, and two processor sockets with 224 logical processors. The outside auditor ran on
another node of the same cluster. `data/README.md` lists every run and the numbers it supports.

## Citation

If you use this code or these records, please cite the paper. `CITATION.cff` has the entry.

## Licence

The code is under the Apache License 2.0 (`LICENSE`). The records, the tables and the text are under CC BY 4.0
(`LICENSE-data`).

## Contributing

Questions, attacks on the method and reruns on other hardware are welcome. Please open an issue.

## Acknowledgments

We thank the Verifiable Compute Foundation for access to the VCF Cluster, and Lucid Computing, which operates it, for its
support.
