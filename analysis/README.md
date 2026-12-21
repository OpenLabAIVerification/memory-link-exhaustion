# Analysis

These are offline scripts over `data/`, in Python 3.9 or later with the standard library only.
`reproduce/paper_numbers.py` imports them. Each script also writes its derived table when run alone, from the
repository root. Each creates OUT if it does not exist, and the three can write into the same OUT, since their file
names differ:

```
python3 analysis/outside.py OUT       # OUT/groups.csv, OUT/stretches.csv: the outside-auditor runs
python3 analysis/launches.py OUT      # OUT/detect.csv: median and extremes per run, share, mode and clock
python3 analysis/link_stream.py OUT   # OUT/link_stream.csv: the link-stream run per shape and mode
python3 -m unittest discover -s analysis
```

| module | what it computes |
|---|---|
| `records.py` | reads CSV files, plain or `.csv.gz`, and JSON; computes medians and quantiles (linear interpolation at q(n-1)); applies the detection rule (`separated`: every answer slower than every honest answer) |
| `launches.py` | the launches that count, for each program on the GPU server (offloading, neighbouring GPU, rebuilding, batched fetches, throughput sweeps, processor route, single-read latency, gathers), and the statistics over them: first share detected, best observed rate, best median time |
| `outside.py` | joins the two sides of each outside-auditor session by nonce; computes the round trip, the server's own time and the GPU span; applies single-answer detection and the group rule (groups of k consecutive answers per block of 100); finds the delayed answers and their stretches |
| `link_stream.py` | the link-stream run: service times per mode and shape, the answers that read a skipped chunk, the stream's delivered rate and the link's best bulk rate |
| `test_analysis.py` | hand-made fixtures for each rule: medians of even counts, the detection rule and its ties, counted launches, the group rule, stretches, the nonce join, the stream rate |

The definitions in the docstrings are those of the paper (Section 6 and Appendix H). `reproduce/README.md` says
which number uses which.

The group rule of `outside.py` (ten groups of 10 consecutive answers per block of 100) is exploratory: it was chosen
after the first four outside-auditor runs of 4 December (folders `2026-12-04-outside-auditor-2-neighbour` to
`2026-12-04-outside-auditor-5-host`) had been seen.
