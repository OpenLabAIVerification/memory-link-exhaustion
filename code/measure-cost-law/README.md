# measure-cost-law: GPU and network measurements for the cost law

The programs in this folder measure the hardware quantities the paper's cost law uses: how fast a GPU answers the
challenge from its own memory, from pinned host memory, from a neighbouring GPU, or by rebuilding missing lines, how
fast the processors answer it, and the network delay seen by an outside auditor. Every program writes one run
directory of raw files. The tables are recomputed from these files without a GPU.

## Layout

| Folder | What it holds |
|---|---|
| `mcl/` | the programs (`python -m mcl.<name>`), the challenge in Python (`spec.py`) and the CUDA kernels (`*.cu`) |
| `cpu/` | the processor route in C (`mcl_cpu.c`) and the gather library of the batched adversary (`mcl_batched.c`) |
| `pi/` | the outside auditor that times challenges over TCP (`auditor.py`) |
| `net/` | the network-delay measurement (see `net/README.md`) |
| `slurm/` | the environment setup, the job scripts and the scripts that submit and collect them |
| `tests/` | the tests (no GPU and no Slurm needed) |

## Programs

| Program | What it measures |
|---|---|
| `chase` | device-service time and warm host-response time of the challenge with the region in GPU memory |
| `cpu_route` | the same challenge answered by the processors from host memory |
| `latency` | latency of single dependent reads per route (GPU memory, host memory, neighbouring GPU) |
| `throughput` | random-line read rate per route over a sweep of offered parallelism, and the processors' rate |
| `detect` | response time with a share p of the lines on a slower route (host, neighbouring GPU, or rebuilt) |
| `detect_batched` | the same with a batched adversary that gathers the missing lines from host memory |
| `link` | capacity of the host link, and delivery of scattered lines gathered by the processors |
| `linkpool` | link exhaustion with a random pool streamed into a ring buffer on the GPU |
| `remote` | the GPU side of an outside-auditor session (`pi/auditor.py` is the other side) |
| `selfcheck`, `pinprobe` | the environment and the kernels' correctness; whether the pinned host region can be allocated |
| `smoke_report`, `gate`, `evidence` | the checks that decide whether a run, a job or a smoke job is complete evidence |
| `summarize`, `report`, `remote_report`, `twoday` | the tables recomputed from the raw files (no GPU) |

`python -m mcl.<name> --help` lists every option; the module docstring gives an example. `summarize` is the exception:
it has no options and takes only run directories. Without arguments it prints its usage; `--help` is taken as a run
directory and fails with "no readable meta.json".

The rates of `chase`, in lines per second for k lines per challenge and times in ms, are
1000·k/median(device_service_ms) and 1000·k/median(host_response_ms).

Every measuring program checks its answers against the Python reference of the challenge (`mcl/spec.py`) and records
the check in `meta.json`, but not all of them check before they time:

- before timing: `chase` (every configuration; `--no-check` skips the check), `throughput` (every GPU
  configuration), `detect` and `detect_batched` (every share p), `remote` (before the session), `linkpool` (a check
  launch at the first block of each mode, and later every timed launch on one sampled chain);
- after timing: `latency` checks the final value of the first launch of each route at each region size, after that
  launch was timed (`--ref-check all` checks every launch, `none` none); `cpu_route`'s processor program answers the
  check nonce before its timed launches, and the answers are compared with the reference after them; `link` verifies
  every transfer and delivery just after it, outside the timed interval.

## Environment

The programs need Python 3.9 to 3.12, CuPy, NumPy, NVML and NVRTC at the versions pinned in `requirements.txt`, an
NVIDIA GPU, and `cc` for the processor route. On the login node, from the repository root, once:

```bash
bash code/measure-cost-law/slurm/setup.sh
```

It creates the virtual environment `$HOME/mcl-venv` (`MCL_VENV` names another), installs the pinned packages and
writes a verification stamp. `run_all.sh` and the job scripts that source `slurm/common.sh` (every `slurm/*.sbatch`
except `remote_auditor.sbatch`) refuse an environment without a valid stamp and run the programs with its
interpreter. `remote_auditor.sbatch`, the outside auditor's job, runs `pi/auditor.py` with the node's `python3`
(standard library only); `net/` uses `python3` or `NET_PYTHON`. `setup.sh` does not put the environment on your
`PATH`: for a program started by hand, use its interpreter, for example
`~/mcl-venv/bin/python -m mcl.chase --help` from `code/measure-cost-law`.

## Running the jobs on a Slurm cluster

On the login node, from the repository root:

<!-- three-commands -->
```bash
bash code/measure-cost-law/slurm/setup.sh
bash code/measure-cost-law/slurm/run_all.sh
bash code/measure-cost-law/slurm/collect.sh
```

`run_all.sh` needs the GPU nodes' feature, from `--constraint FEATURE` or `MCL_GPU_FEATURE` (see *Settings*). It
submits the smoke job first and then, in order, `latency`, `throughput`, `detect_64`, `detect_128`, `chase`,
`cpu_route_64`, `cpu_route_128` and `cpu_route_256`, each after the previous one, and each only if the smoke job
passed (`afterok`). `--only` submits a subset and the optional jobs (`link`, `detect_batched_64`,
`detect_batched_128`, `detect_peer`, `detect_regen`, `remote`); `--help` lists every option. `--dry-run` prints the
sbatch commands and submits nothing. The jobs `linkpool.sbatch` and `linkpool_smoke.sbatch` are submitted
directly, for example `sbatch --constraint=FEATURE code/measure-cost-law/slurm/linkpool.sbatch`.

`MCL_SBATCH_ARGS` passes `--account=`, `--qos=` and `--reservation=` to every job that `run_all.sh` submits, except
that the outside auditor's job does not get the reservation. A job script submitted by hand with `sbatch` does not
read `MCL_SBATCH_ARGS`: give these options to `sbatch` yourself.

`run_all.sh` refuses to submit while a job of an earlier submission may still run. On a real submission (not
`--dry-run`, which only warns), the overlap check refuses (exit 3) when

- (a) a job whose ID is listed in a manifest, whatever its name, is in squeue in a state that is not an end state; or
- (b) a job whose ID no manifest lists, whose name starts with mcl-, is COMPLETING.

The check considers no other job of the user, and no other state of such a job is checked;
`bash code/measure-cost-law/slurm/queue.sh` lists the jobs of every submission. `run_all.sh` also
exits 3 when the smoke gate of `--smoke-passed` is closed; every other refusal exits 2.
The scripts never cancel a job.

`collect.sh` runs when every job of the submission is absent or in an end state. It checks each job's runs with
`python -m mcl.evidence` and packs them into `experiments/measure-cost-law/bundles/<name>/<name>.tar.gz` with a
report whose `status:` line is COMPLETE only if every planned job was submitted, completed, and left a complete run
of every variant its script makes.

## The smoke job

`slurm/smoke.sbatch` runs on two GPUs; its measuring steps use a 1 GiB region (`pinprobe` allocates the full pinned
host region, `MCL_HOST_SIZE`, 60 GiB by default):

- always: `selfcheck`, `pinprobe`, `chase` (checked against the processor program too), `latency`, `throughput`,
  `cpu_route` and `detect` on the host route; the smoke report's required items judge these steps;
- optional steps: `link` and `detect_batched` (skipped with `MCL_SMOKE_BATCHED=0` or `run_all.sh --smoke-no-batched`),
  `detect` on the neighbouring GPU and on rebuilt lines, and, only with `MCL_SMOKE_REMOTE=1` or
  `run_all.sh --smoke-remote`, four loopback sessions of `remote` (host or neighbouring-GPU route, sleeping or
  polling);
- last, `mcl.smoke_report` judges the job's run directories. The smoke job passes when every required item passes.
  An optional step that did not run or did not pass closes the gate of its own production job (`link`,
  `detect_batched_*`, `detect_peer`, `detect_regen`, `remote`), which `run_all.sh --smoke-passed` checks with
  `mcl.gate` before it submits that job; an optional step that ends for a job-wide reason stops the smoke job's GPU
  steps and opens no gate. A passing smoke job therefore does not show that the optional steps ran or passed.

The link stream (`linkpool`) is not in the smoke job. `slurm/linkpool_smoke.sbatch` is its short run on one GPU
(`linkpool` on an 8 GiB pool, then `link`), and `slurm/linkpool.sbatch` does not depend on a smoke report.

## The smoke job without Slurm

On a machine with two NVIDIA GPUs and no Slurm, after `setup.sh`, the smoke job runs with plain `bash` from the
repository root:

```bash
SLURM_JOB_ID=1 SLURM_CLUSTER_NAME=local MCL_CONSTRAINT=local bash code/measure-cost-law/slurm/smoke.sbatch
```

The smoke report needs a job number and records the cluster and the constraint; any labels do. Add
`MCL_NUMA_NODE=none` if `numactl` is missing, `MCL_HOST_SIZE=8GiB` (or another size) if 60 GiB cannot be page-locked,
and `MCL_SMOKE_BATCHED=0` to skip the two batched steps. With one GPU the job runs, but the report fails: the
neighbouring-GPU route is a required item.

## Output

Each run writes a new directory `experiments/measure-cost-law/<program>-<time>-<host>[-j<job>][-<tag>]/` under the
repository root (`--out-root` names another parent):

- `results.csv`: one row per measurement (per challenge; per read for `latency`), raw; `launches.csv` for `latency`;
- `meta.json`: host, GPU, versions, arguments and seeds, nonce range, checks, coverage, the git commit and the sha256
  of the code tree, status;
- `stdout.log`, `stderr.log`.

Derived tables, recomputed from these files without a GPU:

- `chase`, `latency`, `throughput`, `cpu_route`, `detect`, `detect_batched` and `link`: `summary.csv` (and
  `tslow.csv`, `best_observed.csv`), written by `python -m mcl.summarize RUN_DIR` only for a complete run; otherwise
  `summary-withheld.json` says why. For other programs `mcl.summarize` prints "nothing to summarise".
- `linkpool`: `python -m mcl.linkpool summarize RUN_DIR [--link-run LINK_RUN_DIR] [--out DIR]`.
- an outside-auditor session has two directories: the GPU side (`remote-*`) and the auditor's session directory,
  which `pi/auditor.py` makes under its `--out-dir`. `python -m mcl.remote_report --job-run REMOTE_DIR --auditor
  SESSION_DIR --out NEW_DIR` joins them, offline, and writes the session's tables, among them
  `remote_verification.csv` (the answers recomputed with the reference; `--verify all` recomputes every answer).
- `python -m mcl.report RUNS_DIR ... OUT_DIR`: the measurement tables of a set of runs.

Slurm logs go to `experiments/measure-cost-law/slurm-logs/`, smoke reports to `experiments/measure-cost-law/`.

The records published in the repository's `data/` are reduced copies of such run directories (no logs, no environment
record, no nonce range, compressed tables), and the programs above need the full ones: on the published records they
refuse, stop with an error or find nothing to do, and an empty result, such as `mcl.report --verify-answers` reporting
0 launches recomputed, is not a check. `mcl.summarize` writes `summary-withheld.json` into the directory it is given,
so run it on a copy. The paper's numbers are recomputed from the published records by `analysis/` and `reproduce/` at
the repository root.

## Tests

The tests need Python 3.9 or later (standard library only), `cc`, `c++` and `bash`; no GPU, no CuPy, no Slurm. The
GPU programs run against a fake CuPy (`tests/fakegpu`), the CUDA kernels are compiled as host C++ (`tests/emu`), and
the Slurm scripts run against stand-in `sbatch`, `squeue`, `sinfo`, `sacct` and `scontrol`. From the repository root:

```bash
cd code/measure-cost-law && python3 -m unittest discover -s tests
```

`-v` lists each test. The suite has 1,224 tests. On our machine (macOS, Python 3.9) one run in one process took about
an hour and ended with `OK (skipped=1)`, the test that needs PyTorch's headers. Tests are skipped only for these
reasons:

- one test needs PyTorch's headers (`MCL_TORCH_INCLUDE`) and is skipped without them;
- five tests need a non-loopback IPv4 address on the machine;
- one test needs the base Python interpreter when the suite runs in a virtual environment;
- one test of the batched library's cancel skips if `cpu/mcl_batched.c` has no cancel (it has one).

## Settings

The scripts name no partition, node feature, node or account of a particular cluster. These variables give them:

| Variable | Used by | Meaning (unset: ...) |
|---|---|---|
| `MCL_GPU_FEATURE` | `slurm/run_all.sh`, `net/run.sh` | node feature of the GPU node: default of `--constraint` and `--echo-constraint` (run_all.sh: required; net/run.sh: no constraint) |
| `MCL_AUDITOR_FEATURES` | `slurm/run_all.sh` | accepted node features of the outside auditor's job, separated by single spaces (not tabs); the first is the default of `--auditor-constraint`, which takes one name (no list, no default) |
| `MCL_AUDITOR_PARTITIONS` | `slurm/run_all.sh`, `net/run.sh` | partitions of the auditor's job, separated by single spaces (not tabs). run_all.sh: the accepted ones, the first being the default of `--auditor-partition`, which takes one name (no list, no default); net/run.sh: the first is the auditor job's partition (the cluster's default partition) |
| `MCL_EXCLUDE_NODES` | `slurm/run_all.sh`, `net/run.sh` | nodes the auditor and network jobs never use (`sbatch --exclude`; none) |
| `MCL_REFUSED_NODES` | `net/run.sh`, `net/common.sh` | a node name or feature containing this text is refused, and a network job on a node whose name starts with it stops (none) |

The job scripts carry no `#SBATCH --constraint`, `--partition` or `--exclude` line: `run_all.sh` and `net/run.sh` give
them on the sbatch command line, and a script submitted by hand takes them as sbatch options.

## How this tree differs from the code that ran

This is the code that wrote the records (`data/VERSIONS.md` names its versions), prepared for publication. It differs
from the files that ran in these ways:

- comments and docstrings were removed or shortened;
- messages, help texts and a few descriptions that the programs write into `meta.json` lost the internal references
  they carried: 91 string constants in 22 Python files, a few of them phrases about dates and our earlier work, and
  20 messages of the shell scripts, 17 in `slurm/` and 3 in `net/` (each message whose wording changed, counted once,
  with those that changed together with a setting; the new messages that check the settings are not counted);
- two of the 91 strings are not messages: they are the defaults of `--day1` and `--day2` of `mcl.twoday`, the offline
  comparison of two days' tables. They name two of our runs directories, and they lost our cluster's name, so
  without these two options `twoday` now compares bundles of other names than before and selects other rows; with
  both options given, it behaves as before;
- the names of the cluster's partitions, nodes and paths became settings that the user provides (*Settings* above);
- in the tests, files (one fixture among them), classes, methods and other names were renamed; a few tests were
  adapted to these changes (expected strings and file hashes), one helper names its scratch folder by class and
  test, and one test that ran only where our results were present now runs on a made-up input name; tests of our
  working notes and tests that need our unpublished results were removed, with the helpers only they used.

Counted against the last version that ran (`1738be56`, which wrote the runs of 4 December), whose suite has 1,351
tests: 1,224 of them are in this tree, some under new names, and 127 were removed: 16 tests of our working notes, 110
tests that need our unpublished results, and one test that compared the SHA-256 of `pi/auditor.py` with a fixed value,
the hash of a copy of the file with its comments. Three test modules added after `1738be56`, with 89 tests of our
private results (three of them checks of that file's SHA-256), are not included.

Apart from the strings above, no statement, number, option or record key of the programs in `mcl/`, `cpu/` and `pi/`
changed.
