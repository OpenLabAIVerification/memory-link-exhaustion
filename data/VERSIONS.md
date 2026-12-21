# Code versions behind the records

Five successive versions of the programs in `code/measure-cost-law/` wrote the records in this folder. This
repository publishes the last of them. Each run's `meta.json` names the version that wrote it:

- for the programs on the GPU server, `git.commit` and `code_tree_sha256`, a digest of the program tree;
- for the outside auditor, `auditor_file_sha256`, the SHA-256 of its program file.

Every recorded `git.code_dir_dirty` is false.

## Which version wrote which folder

| data folder | version | recorded digest |
|---|---|---|
| `2026-11-29-latency`, `2026-11-29-throughput`, `2026-11-29-host-memory`, `2026-11-29-response-time` | `7069558b` | `code_tree_sha256` `9fbe3182af30ed1f1899ea4cf7e94c4eddfc281ad547832aed200859d5800b4a` |
| `2026-12-01-neighbour-gpu`, `2026-12-01-processors`, `2026-12-01-processor-throughput` | `ced044a3` | `code_tree_sha256` `112164718376512d156be74a1ce363561dbc4f0fcc6023f8980ca0762b4aefd6` |
| `2026-12-02-gather`, `2026-12-02-batched` | `e916ff8b` | `code_tree_sha256` `318d9c7299edfe56aff93be32ad6a9a76e677c1153270b80438022598a3a14cd` |
| `2026-12-03-rebuild` | `cb930928` | `code_tree_sha256` `b023a25d7602f08ea2c89b60c4ed7f556116885a3e03d89ed44d2fb5c9a073de` |
| `2026-12-03-outside-auditor-1-host` | `cb930928` | GPU server: `code_tree_sha256` `b023a25d7602f08ea2c89b60c4ed7f556116885a3e03d89ed44d2fb5c9a073de`; auditor: `auditor_file_sha256` `c7995446029f9166b758af0dd70c53e483a26c87425cac83663fe9f74af236fd` |
| `2026-12-04-link-stream` | `1738be56` | `code_tree_sha256` `4ab9544e3c83fe49ab51ad4828ea454a66ba22537bab8af77968ef75c8d7350e` |
| `2026-12-04-outside-auditor-N-host`, `2026-12-04-outside-auditor-N-neighbour` (N = 2 to 11) | `1738be56` | GPU server: `code_tree_sha256` `4ab9544e3c83fe49ab51ad4828ea454a66ba22537bab8af77968ef75c8d7350e`; auditor: `auditor_file_sha256` `249a92dccadb090c62547732245888f532f155d85e51e126c563d9529894c9ba` |
| `2026-12-03-sash-rebuild-benchmark` | none: SASH's own benchmark (see its README) | none |

These commits and digests identify the authors' development repository. They cannot be recomputed from the published
tree, whose files differ from those of the last version that ran (`1738be56`) in these ways, and in no other:

- comments and docstrings were removed or shortened;
- messages, help texts and a few descriptions that the programs write into `meta.json` lost the internal references
  they carried: 91 string constants in 22 Python files, and 20 messages of the shell scripts, 17 in `slurm/` and 3 in
  `net/` (each message whose wording changed, counted once, including those that changed together with a setting; the
  new messages that check the settings are not counted);
- two of the 91 strings are not messages but the defaults of `--day1` and `--day2` of `mcl.twoday`, an offline
  comparison of two days' tables: they name two bundles of runs and lost the cluster's name, so without these two
  options `mcl.twoday` selects other rows than before;
- the names of the cluster's partitions, nodes and paths became settings that the user provides;
- in the tests, files, classes and methods were renamed; a few tests were adapted to these changes, and one test that
  ran only where the authors' results were present runs here on a made-up input name. Of the 1,351 tests of `1738be56`,
  1,224 are in the published tree and 127 were removed: 16 tests of the authors' working notes, 110 that need their
  unpublished results, and one retired check of the SHA-256 of `pi/auditor.py`. Three test modules added after
  `1738be56` (89 tests) are not included.

`code/measure-cost-law/README.md` lists these changes.

None of these changes touches the program logic. The program logic of `code/measure-cost-law/` is that of version
`1738be56`, so the runs of 4 December used the published logic. For each of the four versions before it, the sections
below list the logic changes between that version and the published code that lie on the path of that version's runs.
A path covers the measuring programs, the modules they import, the gate and smoke programs that run before them in the
same submission, and the job scripts. Each change has one of four labels:

- **measurement**: the change can alter a recorded value (the challenge, the kernels, the placement, the timers, the
  statistics, or what a run writes to `results.csv`), or adds work inside a timed interval;
- **failure handling and records**: signals, watchdogs, exit statuses, gate and smoke checks, submission checks, and
  extra metadata;
- **used by these runs, same behaviour**: code these runs executed that was moved, with the same steps in the same
  order;
- **not used by these runs**: options and routes added later whose defaults leave these runs' computation as it was.

Comments and docstrings are not compared.

## Version `7069558b` (the folders of 29 November)

Measurement:

- `mcl/gpu.py`, `Chaser.run`: the wait for the GPU inside the host-timed interval of a response challenge
  (`mcl.chase`, `mcl.detect`) first tests whether a bound on the wait was set. As an isolated Python operation, this
  test costs about 42 ns per challenge on a test computer (see the last paragraph); the smallest recorded host
  response time in these folders is 0.102 ms.
- `mcl/detect.py`: inside the host-timed interval of each challenge, after the time stamp of the nonce, this version
  read the address of the copy of the slow lines from its region object (`host.ptr`). The published code reads it once
  before the timed loop and passes the same address. The cost of that lookup was not measured.

Not used by these runs:

- `mcl/detect.py`: the neighbouring-GPU route and the rebuild route (`--slow-route peer`, `regen-pad`) were added.
  With the default host route, the regions, the kernel module, the reference check and the columns of `results.csv`
  are as before, and the timed loop differs only by the address lookup above.
- `mcl/kernels.cu`: the rebuild route's kernels were added under their own preprocessor branch. The preprocessed
  source of the kernel modules these runs compiled (`MCL_DETECT` 0 and 1, every line size) is identical.
- `mcl/gpu.py`: a region filled with the rebuild route's pad, its kernel module, and a parameter to skip the second
  request for neighbour access were added. Kernel modules 0 and 1 are compiled with the same options.
- `mcl/spec.py`: the reference computation gained a content argument whose default computes what it computed before.
  The pad generator was added.
- `mcl/support.py`, `mcl/summarize.py`: minimum sample counts and summary writers for the batched programs were
  added. The other programs' values are unchanged.

Failure handling and records:

- `mcl/runlog.py`:
  - SIGTERM ends a run once, and SIGINT is handled the same way.
  - A signal during the finalisation is recorded, not raised.
  - A process-wide fail-closed state ends the process with exit status 11 when device work cannot be shown finished.
  - A watchdog thread bounds the batched programs' waits. For the other programs, only a deadline is stored around
    the untimed waits, and no thread is started.
  - New statuses and reasons are recorded in `meta.json`.
- `mcl/gpu.py`:
  - The untimed waits (opening a GPU, zeroing, filling and freeing a region, closing) go through that bounded wait.
  - A pinned release that failed is recorded and never retried.
  - Errors when closing a GPU are recorded.
  - Once the process has failed closed, nothing more is freed.
- `mcl/common.py`: exit statuses 8 to 11 were added. The gate before measuring also checks the smoke report's items for
  the program.
- `mcl/evidence.py`, `mcl/smoke_report.py`, `mcl/gate.py`: the checks of records, of the smoke report and of the gate,
  extended to the programs added later.
- `slurm/common.sh`: the job-wide stop, optional steps, and a deadline for the batched programs' time budget. A job
  skips its remaining runs after a run that ends with exit status 11, and, where the job script turns the stop on,
  after a run that ends with status 6 to 10 or by a signal (in the batched route's jobs, also after any other failure
  except exit status 3 or 5).
- `slurm/smoke.sbatch`: optional smoke steps for the later programs, and a rule for its required steps. A required
  step that fails makes the smoke job fail (its exit status is 1). Only an exit status of 6, 7 or 11, or a signal,
  also skips the later steps; after any other failure they still run. The smoke report runs in every case.
- `slurm/run_all.sh`: the options and jobs of the later programs, and checks of the submission. The jobs of these
  runs are submitted as before.
- `slurm/collect.sh`: the checks of the outside auditor's records.

## Version `ced044a3` (the folders of 1 December)

Measurement:

- `mcl/gpu.py`, `Chaser.run`: the same test inside the host-timed interval of a response challenge of
  `mcl.detect --slow-route peer`: about 42 ns per challenge as an isolated Python operation on the test computer. The
  smallest recorded host response time in `2026-12-01-neighbour-gpu` is 0.118 ms.
- `mcl/detect.py`: the same address lookup inside the host-timed interval as in version `7069558b`; here the copy of
  the slow lines is on the neighbouring GPU. Its cost was not measured.

The processor runs (`mcl.cpu_route`, and `mcl.throughput --routes cpu`) do not use these code paths.

Used by these runs, same behaviour:

- `mcl/detect.py`: the setup of the neighbouring-GPU route (opening the second GPU, enabling access to it, recording
  the route in `meta.json`), which `2026-12-01-neighbour-gpu` used, moved into two functions that the outside
  auditor's GPU-side program also uses. Compared line by line, the steps, their order, the messages and the record are
  the same.

Not used by these runs:

- `mcl/detect.py`: the rebuild route.
- `mcl/kernels.cu`, `mcl/gpu.py`, `mcl/spec.py`: the rebuild route, as for version `7069558b`.

Failure handling and records:

- `mcl/runlog.py`:
  - SIGTERM ends a run once, and SIGINT is handled the same way.
  - A signal during the finalisation is recorded, not raised.
  - A rule sets the exit status when the finalisation itself fails.
  - A watchdog thread bounds the batched programs' waits. For the other programs, only a deadline is stored around
    the untimed waits, and no thread is started.
- `mcl/gpu.py`:
  - The untimed waits go through that bounded wait.
  - The process counts as failed closed until a GPU's first work is shown finished.
  - A pinned release that failed is recorded and never retried.
  - Errors when closing a GPU are recorded.
- `mcl/common.py`: the gate passes the polling mode to the outside auditor's checks.
- `mcl/evidence.py`, `mcl/smoke_report.py`, `mcl/gate.py`, `slurm/run_all.sh`, `slurm/collect.sh`,
  `slurm/smoke.sbatch`, `slurm/common.sh`: as for version `7069558b`, for the programs added after `ced044a3`.

The processor programs (`mcl/cpu_route.py`, `mcl/cpu.py`, `cpu/mcl_cpu.c`, `mcl/throughput.py`) have the same logic as
the published code.

## Version `e916ff8b` (the folders of 2 December)

Measurement: none. The batched programs and their modules (`mcl/detect_batched.py`, `mcl/link.py`, `mcl/batched.py`,
`mcl/budget.py`, `mcl/unit_cost.py`, `cpu/mcl_batched.c`, `mcl/kernels_batched.cu`), and `Chaser.run` in
`mcl/gpu.py`, have the same logic as the published code.

Not used by these runs:

- `mcl/gpu.py`, `mcl/kernels.cu`, `mcl/spec.py`: the rebuild route, as for version `7069558b`.

Failure handling and records:

- `mcl/common.py`: the gate passes the polling mode to the outside auditor's checks.
- `mcl/evidence.py`, `mcl/smoke_report.py`, `mcl/gate.py`, `slurm/run_all.sh`, `slurm/collect.sh`,
  `slurm/smoke.sbatch`: as for version `7069558b`, for the programs added after `e916ff8b`.

## Version `cb930928` (the folders of 3 December)

Measurement, all in the outside auditor's runs (`2026-12-03-outside-auditor-1-host`); polling was off in these runs:

- `pi/auditor.py`, `Conn.recv_frame` (the auditor's wait for a reply and the GPU server's wait for the next frame): a
  test of whether polling is on before each blocking receive, about 13 ns per receive as an isolated Python operation
  on the test computer. The smallest recorded round trip is 0.774 ms on the auditor, and the smallest recorded own
  time 0.225 ms on the GPU server.
- `mcl/remote.py`, `GpuBackend.serve`: the same test before the blocking synchronisation after each launch, about
  13 ns per launch on the test computer. The smallest recorded launch-to-done time on the GPU server is 0.195 ms.
- `pi/auditor.py`, `Auditor._gap`: the same test before the sleep until the next send, about 40 ns per gap on the
  test computer. The smallest recorded gap between a reply and the next send is 0.111 ms.

The rebuild runs (`2026-12-03-rebuild`) have no change of this kind.

Not used by these runs:

- `mcl/remote.py` and `pi/auditor.py`: polling (`--spin`) and the neighbouring-GPU route of the GPU server
  (`--slow-route peer`, `--peer-device`), with their columns. With the defaults, the GPU server's `results.csv` and
  the auditor's `challenges.csv` have the same columns as before, and so do the `blocks.csv` and `pings.csv` of both
  sides, which the published records leave out.
- `mcl/detect.py`: the neighbouring-GPU setup moved into shared functions, as for version `ced044a3`. The rebuild
  route does not use it.
- `slurm/remote.sbatch`, `slurm/remote_auditor.sbatch`: settings for the route, polling and the auditor's share grid.
  With the defaults, the command lines are those these runs used.

Failure handling and records:

- `mcl/remote.py`, `pi/auditor.py`: the polling mode and the route are recorded in `meta.json` (plan, session),
  in the geometry the GPU server sends before the session, and in the auditor's summary.
- `mcl/common.py`: the gate passes the polling mode to the outside auditor's checks.
- `mcl/evidence.py`, `mcl/smoke_report.py`, `mcl/gate.py`: the checks of the outside auditor's records and of the
  smoke report by route and polling mode.
- `slurm/run_all.sh`, `slurm/collect.sh`, `slurm/smoke.sbatch`: the route and polling options, their submission
  checks, and optional smoke steps.

## The costs of the added tests

The figures of 42, 13 and 40 ns are costs of isolated Python operations. A micro-benchmark timed the statement of the
older version and the published one in a loop, on a desktop computer (Apple arm64, Python 3.9.6), with the GPU wait,
the socket wait and the sleep replaced by calls that return at once. They are not increments to the times recorded on
the H100 server, which ran Python 3.12.16 (the auditor's nodes Python 3.12.3), and no correction of a recorded time
follows from them. Device-service times and GPU spans are taken from CUDA events and include none of these tests.
