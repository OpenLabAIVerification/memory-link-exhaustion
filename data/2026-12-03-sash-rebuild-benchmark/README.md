# SASH's rebuild benchmark on our H100 (3 December 2026)

This is SASH's own benchmark, from their public repository, run on one H100 of the GPU server: the benchmark's files
are those of SASH's commit below (see *How we ran it*). The paper uses it in Table 2 (last row) and in Section 6
("SASH's rebuild benchmark ... added 17.0 ms ... 25.1 ms ... 6.15 ms").

**The code is not here.** It is in SASH's public repository:

- repository: <https://github.com/sg-ai-safety-hub/verification-arena>
- commit: `9dfbc91469c4c4e388fab4827f72da4813d04164`
- benchmark file: `schemes/memory_link_exhaustion/tests/bench_regen_probe_gpu.py`

**How we ran it.** We ran the benchmark module at that commit with no argument, from the repository's root, inside a
container built from a checkout of that commit, on one GPU:

```
python3 -m schemes.memory_link_exhaustion.tests.bench_regen_probe_gpu
```

These are its default settings: an 8 GiB arena, page fractions 0.1, 0.3, 1, 3, 10 and 100%, and restore sizes 0.25 to
2 GiB. Each point is the median of the benchmark's own launches, as its source at the commit above sets them: 15
after 3 warm-ups for the all-resident point and each page fraction, the points the paper uses, and 10 after 2 for
each restore size. The log does not record these counts. The benchmark compiles its CUDA extension on first use; the
log has no time for that build.

Our job script set up the container and started the module in it directly, without binding it to a list of
processors. The job was allowed 16 logical processors, `56-63,168-175` (`JOB_CPUS_ALLOWED` in `job.env`). `job.env`
also records three processor lists that the script computes for SASH's scripts and its verifier, neither of which ran
in this job: `PIN_CPUS` (`56-63,168-175`, the list that SASH's scripts, as patched by us, give to `taskset`), and
`VERIFIER_GPU_CPUS` (`60-63,168-175`) and `REVEALER_CORE` (`60`), the processors that SASH's verifier, as patched by
us, would choose for itself. The checkout from which the container was built carried five patches of ours to seven
other files of SASH's repository (its prover, its verifier and five files of its scripts), which the benchmark does
not import. Before and after the run, the job compared 27 files with the commit by SHA-256
(the benchmark file, the scheme's `encodings/` and `gpu/` folders, and SASH's licence) and found them equal both times
(`CHECK_BEFORE=OK`, `CHECK_AFTER=OK`). That job script, and the job's record of this check, are not published.

**Run conditions, as the paper states them (Appendix H).**

- The benchmark did not have the server to itself. It had 16 logical processors (`JOB_NUMCPUS=16` in `job.env`), out
  of the server's 224, 208 of which jobs could use (`NODE_CPUTOT`, `NODE_CPUS_SCHEDULABLE`). One other job was running
  when it started (`OTHER_JOBS_START=1`). The record does not say whose job it was.
- GPU clocks were sampled only before and after the run, not at launch: SM 345 MHz before (idle) and 1,980 MHz after
  (`gpu-before-after.txt`, the fourth field of each `SMI=` line).
- It was one run.

## Files

| file | content |
|---|---|
| `regenbench.log` | the benchmark's output. The lines `arena ... all resident: ... ms` and `regenerate ...% of pages: butterfly ... ms (+ added)` give the numbers of the paper. |
| `job.env` | the job's record, written by our job script: processors, other jobs at start, GPU label. Its first line, a comment naming that script, has been removed. |
| `gpu-before-after.txt` | the CUDA toolkit and PyTorch versions (`NVCC_RELEASE`, `NVCC_VERSION`, `TORCH`), and `nvidia-smi` lines before and after (name, GPU label, SM clock, maximum SM clock, memory clocks, power, temperature, clock-event reasons, performance state) |
| `exit-status.txt` | the benchmark's exit status (`RC=0`) and start and end times (UTC) |

One file of the job's record is not here: its check of the 27 files against the commit, before and after the run
(above).

Paths, the GPU's UUID and PCI bus ID, and the node name have been replaced by `<path>`, `gpu2` and `gpu-server`.
