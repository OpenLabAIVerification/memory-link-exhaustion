# Reproducing the paper's numbers

From the repository root, with Python 3.9 or later and nothing else (no GPU, no network, no package):

```
python3 reproduce/paper_numbers.py                  # every number; exit status 0 when all are OK
python3 reproduce/paper_numbers.py --only "Table 2"  # or "Table 3", "Section 6", "Appendix H"
python3 reproduce/paper_numbers.py --csv rows.csv    # also write the rows
python3 -m unittest discover -s reproduce            # tests, including one full run (about two minutes)
python3 -m unittest discover -s analysis
```

Each output row gives the place in the paper, the status (OK or MISMATCH), the printed value, the computed value
rounded as printed, the quantity, and in brackets the computed value at full precision (or the evidence for a yes or
no). The script reads `data/` with the modules of `analysis/`. The paragraphs below say how each group of numbers is
computed, in the paper's terms.

**Common rules.** A *median* is the middle value. For an even count it is the mean of the two middle values. A share
is *detected* when every answer at that share took longer than every honest answer (share 0) of the same run, shape
and clock. A tie does not count. The *smallest share detected* is the smallest tested share with this property. For
the rows that vary a share of lines, a *slowdown* is the median answer at a share of 1% divided by the median honest
answer on the same clock. The shares and the 1% rule do not apply to the processors, which vary no share (below). SASH's
slowdown is divided by its own all-resident time (below). Values are rounded the way the paper prints them and compared
as text.

**Service time (Table 3; Table 2 rows 1, 4 and 7).** The GPU's own clock, from `device_service_ms` in `results.csv`,
with `timing = service`. A launch counts when it is not a warm-up, its hold succeeded (`hold_ok = 1`) and both
intervals are positive. Each share and shape has 100 counted launches. The ratio ρ/ρ_H of Table 3 is the best rate of
the host route at the same line size (below) divided by k / (median honest service time), with k = 1,024 x 64 x ν
line visits per answer.

**Rates and single reads (Section 6).** A *rate* is the highest per-configuration median of `logical_lines_per_s`
over non-warm-up launches of the configurations whose check passed (`checks` in `meta.json`). Single-read times are
the median of `ns_net` over every timed read of a route and region: 5 launches of 20,000 dependent reads. `ns_net` is
the read's cycles minus the timer's overhead, converted with its launch's mean nanoseconds per cycle.

**Batched fetches (Table 2 row 3 and note c).** The host's response time, `host_response_ms` with
`timing = response`, of counted launches whose answer matched the reference (`answer_ok = 1`). Detection compares
the batched mode with itself at share 0. The slowdown is against the honest program (mode `honest`). The plain read is
mode `gpuload_cycle`. The gather rate is the best per-configuration median of verified 64-byte gathers.

**Processors (Table 2 row 6 and note f).** The processor program answers the whole challenge from host memory: no GPU
holds any state, and no share is varied. For each of 27 shapes, its best median time over its worker-group settings
(10 launches each) is divided by the GPU's best median warm response time on the same shape. That GPU time comes from
a separate GPU run (`2026-11-29-response-time`, over its kernel modes).

**Outside auditor (Table 2 row 2, notes a, b, d; Section 6; Appendix H).** The auditor's and the server's records
of each challenge are joined by nonce. The *auditor's clock* is the round trip, receive minus send on the auditor. The
*GPU span* is the server's GPU-event time, taken with no hold. Single answers use the detection rule above. The group
rule splits each block of 100 answers into ten groups of 10 consecutive answers. A share is caught when every group
median at that share exceeds the session's largest honest group median. The group rule is exploratory: it was chosen
after the first four outside-auditor runs of 4 December (folders `2026-12-04-outside-auditor-2-neighbour` to
`2026-12-04-outside-auditor-5-host`) had been seen. The *gap* is the smallest group median at 1% minus that largest
honest group median. A *delayed* answer has a round trip minus the server's own time above 3 ms. A *stretch* is at
least 10 delayed answers with at most 5 other answers between consecutive ones. Direction compares each one-way time
with its session's median. The "earlier runs" are the first five outside runs in time order. Polling on and off are
compared by ranking the *first single-answer share*, the smallest share at which single answers are detected. For
each route and shape, every run with polling on is compared with every run with polling off. A run with no detection
ranks above every tested share and ties with another run with no detection. The output counts the route-shape pairs
where every on run ranks at or below every off run, and names those where this holds only through such a tie. The row
"runs detected" counts runs.

**The link stream (Table 2 row 5 and note e).** Service time of valid launches (`valid = 1`) at 64 or 8 reads per
round. An answer "read a skipped chunk" when `readable_withheld` is at least 1. The stream rate is the bytes delivered
during the honest blocks' launch periods (`ready_ns` to `launches_end_ns`) over their total time. The bulk rate is the
best per-configuration median of verified host-to-GPU copies on the same link.

**Rebuilding and SASH's benchmark (Table 2 rows 7 and 8).** Rebuilding uses the service-time rules above. SASH's
numbers come from the lines of its log: the added time at a page probability is the butterfly time minus the time with
everything stored, and the Table 2 slowdown is the butterfly time at 1% divided by that time.

**Run conditions (Appendix H).** Processors are read from `cpu_placement` in `meta.json` and from `job.env` of the
benchmark. The other job is read from `cotenancy.txt`. Clocks are `sm_mhz_*` and `clock_reasons_*` of every per-launch
file that has them. The replayed answers are counted in two derived tables (next section).

## Numbers from derived tables, not recomputed from raw records

Six rows of Appendix H count answers that were recomputed with the reference of the challenge
(`code/measure-cost-law/mcl/spec.py`) and compared with the recorded answers. `paper_numbers.py` does not recompute
these answers. It counts the rows of two tables that the authors' own programs wrote offline, in their repository,
from the full records. `data/` publishes them with the same replacements of names as the records:

- `answers.csv` in `data/2026-11-29-host-memory/` and `data/2026-12-01-neighbour-gpu/`, written by
  `python -m mcl.report --verify-answers` (in `code/measure-cost-law/`). It replayed the first counted launch of each
  share and clock of each run: per answer, the recorded and recomputed answer, and the recorded and recomputed counts
  of reads routed to the copy. Rows: "replayed challenges with equal answers and counts, host memory" (48),
  "replayed challenges, host memory" (48), "replayed challenges with equal answers and counts, neighbouring GPU" (80),
  "replayed challenges, neighbouring GPU" (80).
- `remote_verification.csv.gz` in each `remote-*` folder of the outside-auditor runs, written by
  `python -m mcl.remote_report` from both sides of the session. It lists every answer of the session; the 24 it
  sampled (`verified = yes`) were recomputed, and `equal_to_reference` says whether the answer was equal. Rows:
  "answers recomputed from the reference per session" (24), "of them unequal to the reference" (0).

The published records hold what a replay needs (each answer's nonce, the run's seeds and geometry, and the recorded
answer), but no command of this repository replays them.

## Numbers from the records, not recomputed

- Eight H100 SXM GPUs in the server: the records show one or two GPUs per job, not the server's inventory. The
  device name (`NVIDIA H100 80GB HBM3`) is in `gpus[].name` of every `meta.json` of a run that opened a GPU (71 of
  the 120; the processor runs and the outside auditor's runs have no `gpus`), and the 80 GB is checked.
- SASH's benchmark takes the median of 15 launches, after 3 warm-ups, for the all-resident point and each page
  fraction, which are the points the paper uses. For its restore sizes it takes 10 after 2. These counts are set in
  the benchmark's source (`schemes/memory_link_exhaustion/tests/bench_regen_probe_gpu.py` at commit `9dfbc91`, see
  `data/2026-12-03-sash-rebuild-benchmark/README.md`). Its log does not print them.
