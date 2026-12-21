# Records

These are the records behind every measured number in the paper (Table 2, Table 3, Section 6 and Appendix H).
`reproduce/paper_numbers.py` recomputes the numbers from these files, and `reproduce/README.md` says how.
`VERSIONS.md` says which version of the code wrote each folder.

All runs used the VCF Cluster of the Verifiable Compute Foundation, operated by Lucid Computing.

## Hardware, by neutral labels

- `gpu-server`: the server with eight H100 SXM GPUs (80 GB each). It has two processor sockets and 224 logical
  processors, 208 of which jobs could use. Every GPU run below ran here. The GPUs are labelled `gpu0` to `gpu3` by the
  order of their PCI bus IDs among the four GPUs the runs used. The records do not give the server's own index.
- `auditor-node-1`, `auditor-node-2`: two other nodes of the same cluster. The outside auditor ran here.

The records show the GPUs a job used, one or two per job, not the server's inventory.

## Reduced copies of the records

These records are reduced copies of the files the runs wrote. Measurement cells are unchanged byte for byte.

Replaced: node names, user names, home and cluster paths, GPU UUIDs, PCI bus IDs and IP addresses, by the labels
above, `our-user` and `other-user`, `<path>` and `<address>`; the other tenant's job name in `cotenancy.txt`, by
`other-job`. The cluster's name has been removed from the names of the bundles of runs (`20261129-j7825`), which are in
the `bundle` column of the two `answers.csv` and in the defaults of `code/measure-cost-law/mcl/twoday.py`.

Left out of every run folder: the logs (`stdout.log`, `stderr.log`), the snapshots of the host's memory placement
(`host_numa_snapshots.json`), the checksum lists (`SHA256SUMS`), and the summaries the programs derive from their own
tables (`summary.csv`, `best_observed.csv`, `tslow.csv`, `stream_summary.csv`). Left out of the outside-auditor
records: on both sides, `blocks.csv` (one row per block of challenges) and `pings.csv` (the pings exchanged before
and after the challenges), and on the auditor's side its summary (`summary.json`, `summary.txt`).

Each `meta.json` keeps the run's arguments, plan, checks, placement, GPUs, clocks and timing constants. It leaves out,
among others, the records of the environment and of the host (`host`, `deps`, `nvml`, `node_gpu_facts`, `smi_start`,
`smi_end`, `lscpu`, `numactl_hardware`, `cuda_for_c`, and the build, command and error records of the C programs and
of the kernels), the command line (`argv`), the record of the smoke job whose report opened the gate, the pinned-memory
record (`pinned_host_memory`), the batched programs' time budget (`budget`), the auditor's records of its connection
and of the rendezvous (`peer`, `rendezvous`), and the nonce range (`nonce_range`), which named the job, the cluster and
a path. The response-time runs' `meta.json` also leaves out the region's allocation record (`region`) and the name of
the check level (`checks_level`). The arguments that name addresses, files and folders are left out too (`--listen`,
`--connect`, `--token-file`, `--rendezvous`, `--out-dir`, `--out-root` and the like), and so is the processor program's
`--numactl` prefix, which was empty in these runs. Inside the objects that are kept, the fields that held an address, a
host name or a process number were removed (`session.address`, `session.node`, `session.peer`, `plan.address`,
`job_hello.hostname`, `job_hello.pid`), and so were how a run was bound (in `numa`: the mode, the `numactl` command and
prefix, the re-run under `numactl`, the processor lists `bind_cpus` and `node_cpus`, the GPU's PCI bus ID and four
`*_reason` texts; `numa` keeps the binding's results), the NVRTC library's record (`versions.nvrtc_library`) and
`git.status_porcelain` (empty in every run). Exceptions to these removals, kept with the path or the address
replaced: in the 44 `remote-*` runs, the GPU server's rendezvous file in two fields, `args.rendezvous_file` (its
program's `--rendezvous-file`, not the auditor's `--rendezvous`, which is left out) and `session.rendezvous_file`, both
`<path>`, and the address it listened on (`session.listening`, `<address>` and the port); in the two `throughput` runs
with `--routes cpu`, the processor program's command line and its error output (`cpu_runs[].cmd`, its path replaced by
`<path>`, and `cpu_runs[].stderr`, empty). Process numbers are kept in one place: the 28 runs on the neighbouring GPU
(`2026-12-01-neighbour-gpu` and the six `-neighbour` outside-auditor folders) keep those of their check that the
neighbouring GPU was otherwise idle, in three fields of `slow_route.peer_gpu_otherwise_idle`: `this_process_pid`,
`listed_pids`, and the `pid` column of `compute_apps_before_allocation.out` (whose process names are replaced by
`<path>`).

Three keys of the public `meta.json` were written by no program: we added them as labels in place of the removed `host`
record. `node` is the node's label (`gpu-server`, `auditor-node-1` or `auditor-node-2`); `host_cpu_count_os` is the
number of logical processors the node's operating system reported (224 on the GPU server, 28 on the auditor's nodes);
`gpu_labels`, in the 71 runs that opened a GPU, lists the labels of the run's GPUs, the same as `gpus[].uuid`.

In the descriptions that the programs wrote into `meta.json`, internal references have been removed, a few words were
replaced by the paper's terms (for example "the adversary's"), and a day's name by a description of the runs. The
published code writes these descriptions without the internal references, but a few of its words differ from the
records': it keeps an older word where the records say "adversary" (for example in `plan.device_scope` and
`claim_under_test`), and the batched runs' `plan.time_note` and `plan.geometry` are worded differently.

A CSV over 5 MB, and every CSV of the outside-auditor runs, is stored as `.csv.gz`. The analysis scripts read the
compressed file directly.

Because of this reduction, no run of these records enters the measurement tables of the authors' own table programs
in `code/measure-cost-law/`. `mcl.summarize` refuses the 31 run folders of the programs it summarises (`chase`,
`cpu_route`, `detect`, `detect_batched`, `latency`, `link`, `throughput`) as incomplete evidence (no logs, no
environment record; exit status 1) and writes its verdict (`summary-withheld.json`) into each, so do not run it on
`data/`; on the other 89 (`remote`, `linkpool` and the auditor's) it prints "nothing to summarise" and exits 0.
`mcl.report` finds every run incomplete and tabulates none (exit status 1). It still writes, from these records, its
tables of the runs, their files and their environment, of the coverage of their GPU samples, and of its checks
(`runs.csv`, `sources.csv`, `environment.csv`, `endpoint_coverage.csv`, `checks.csv`), but its eleven measurement
tables (`latency.csv`, `detect.csv`, `throughput.csv` and eight others) hold only the header. With `--verify-answers`
it exits 0 having recomputed no answer (its `answers.csv` holds only the header), which is not a replay.
`mcl.remote_report` and `mcl.linkpool summarize` stop with a Python error: they do not read compressed tables
(`results.csv.gz`, `stream.csv.gz`). The tables of the paper are
recomputed from these records by `analysis/` and `reproduce/`, which only read `data/`; the counts of replayed answers
are read from the two derived tables below. On a complete run folder that a rerun writes, the summaries come from
`python3 -m mcl.summarize RUN_DIR` for `chase`, `cpu_route`, `detect`, `detect_batched`, `latency`, `link` and
`throughput`; from `python3 -m mcl.linkpool summarize RUN_DIR` for the stream (`linkpool`); and, for an outside
session, from `python3 -m mcl.remote_report --job-run SERVER_RUN_DIR --auditor AUDITOR_SESSION_DIR --out NEW_DIR`,
which reads both sides.

## Files of a run folder

A run folder is named `<program>-<start time UTC>-<node>-j<job>-<tag>`. Job numbers are kept as run identifiers.

Every run folder holds `meta.json`: the program's arguments (`args`), its plan and checks, the start and end times,
and, where the program used them, the processor placement, the clock policy and the GPUs. The outside auditor's
`meta.json` has `schedule` (its order of shares and blocks) where the programs on the GPU server have `plan`. Only the
71 runs that opened a GPU have `gpus`: the device name (`gpus[].name`), the device index inside the job
(`gpus[].device_index`) and the GPU label (`gpus[].uuid`); `args.device` is the measuring GPU's index inside the job.
The processor runs (`cpu_route`, and `throughput` with `--routes cpu`) and the outside auditor's runs have no `gpus`.

The other files depend on the program:

- the programs on the GPU server (`chase`, `cpu_route`, `detect`, `detect_batched`, `latency`, `link`, `linkpool`,
  `remote`, `throughput`): `results.csv`, one row per timed launch, or per timed read for `latency`. The columns
  `timing`, `warmup`, `hold_ok`, `device_service_ms`, `host_response_ms`, `p` and `mode` select and time the answers
  where the program writes them. Also, where the program writes them, `launches.csv` (`latency`), and `stream.csv` and
  `blocks.csv` (`linkpool`);
- the outside auditor (`auditor-*`, 44 runs): `meta.json` and `challenges.csv` (send and receive time of every
  challenge on the auditor's clock) only.

Two kinds of file are not records of a run but tables derived from the records offline, in the authors' repository,
by the authors' report programs, from the full records:

- `answers.csv` (in `2026-11-29-host-memory` and `2026-12-01-neighbour-gpu`), written by
  `python -m mcl.report --verify-answers`: the first counted launch of each share and clock of each detection run,
  replayed with the reference of the challenge (`code/measure-cost-law/mcl/spec.py`); per answer, the recorded and
  recomputed answer and the recorded and recomputed counts of reads routed to the copy;
- `remote_verification.csv.gz` (in each `remote-*` folder of the outside-auditor runs), written by
  `python -m mcl.remote_report` from both sides of the session, not by the server as it answered: every answer of the
  session, of which the 24 it sampled (`verified = yes`) were recomputed with the reference (`equal_to_reference`).

No command of this repository remakes these two tables. `reproduce/README.md` lists the rows of the paper that read
them.

In the outside-auditor folders, the route and the polling mode of a session are the GPU server's `args.slow_route`
(`host` or `peer`) and `args.spin` (in `remote-*/meta.json`). The records of 3 December
(`2026-12-03-outside-auditor-1-host`) have neither field, because the version that wrote them had neither option:
their route is host memory and polling was off. The run tags show route and polling too. The server's tag ends in
`-peer` for the neighbouring GPU and in `-spin` when polling was on, so `-peer-spin` marks both. The auditor's tag
ends in `-spin` only. Filter on the server's fields, reading a missing field as `host` and polling off, or on both
server suffixes, not on a final `-peer`.

## Folders

| folder | what | numbers of the paper |
|---|---|---|
| `2026-11-29-latency` | single dependent reads: GPU memory, host memory (1, 8 and 60 GiB), the neighbouring GPU; 5 launches x 20,000 reads per setting | Section 6 (381 ns, 1,676 to 2,136 ns, 1,040 ns); Appendix H |
| `2026-11-29-throughput` | best line-visit rates per route: GPU memory, host memory and the neighbour at 64 and 128 B; 32 processor threads at 64 B | Section 6 (2.2e10, 3.1e7, 4.8e8, 4.2e9); Table 3 ratio; Appendix H |
| `2026-11-29-host-memory` | detection with a share of lines in host memory, four shapes (64 and 128 B lines, 8 and 64 reads per round), 100 answers per share; `answers.csv`: replayed answers (a derived table, above); `cotenancy.txt`: other jobs on the server | Table 2 row 1; Table 3; Section 6; Appendix H |
| `2026-11-29-response-time` | the GPU's best warm response times over 27 shapes | Table 2 note f; Section 6 processor ratios |
| `2026-12-01-neighbour-gpu` | detection with a share of lines on the neighbouring GPU, four shapes; `answers.csv`: replayed answers (a derived table, above) | Table 2 row 4; Section 6; Appendix H |
| `2026-12-01-processors` | the processor program answering the challenge from host memory, 27 shapes, 208 threads, 10 launches per setting | Table 2 row 6 and note f; Section 6; Appendix H |
| `2026-12-01-processor-throughput` | the processor route's rate with 208 threads | Section 6 (8.1e8); Appendix H |
| `2026-12-02-gather` | bulk copies and batched gathers over the host link | Section 6 (5.1e8); Appendix H |
| `2026-12-02-batched` | batched fetches from host memory, four modes, six shapes (64 and 128 B lines; 8 or 64 reads per round with 1,024 chains, and 64 reads with 131,072 chains) | Table 2 row 3 and note c; Section 6; Appendix H |
| `2026-12-03-rebuild` | rebuilding missing lines from the pad, four shapes | Table 2 row 7; Section 6; Appendix H |
| `2026-12-03-sash-rebuild-benchmark` | SASH's rebuild benchmark, from SASH's commit; the checkout carried patches of ours to seven other files, which the benchmark does not import, and the 27 files compared with the commit were equal before and after the run (see its README) | Table 2 row 8; Section 6; Appendix H |
| `2026-12-03-outside-auditor-1-host`, `2026-12-04-outside-auditor-N-host` (N = 4, 5, 8, 10) | an outside auditor on another node times challenges to the GPU server, host-memory adversary, four shapes, four blocks of 100 challenges per share | Table 2 row 2 and notes a, b; Section 6; Appendix H |
| `2026-12-04-outside-auditor-N-neighbour` (N = 2, 3, 6, 7, 9, 11) | the same with the neighbouring-GPU adversary | Table 2 note d; Section 6; Appendix H |
| `2026-12-04-link-stream` | a stream keeps copying a 60 GiB pool into a ring on the GPU while challenges run; honest, no stream, and skipped shares of chunks; with its bulk-rate run on the same link | Table 2 row 5 and note e; Section 6; Appendix H |

The outside-auditor folders are numbered in time order. Each holds four `remote-*` folders (the GPU server's side, one
per shape) and four `auditor-*` folders (the auditor's side). The two sides are joined by the challenge's nonce.

No folder holds records of the network-delay programs (`code/measure-cost-law/net/`). No number of the paper comes
from them.

The series of 29 November (latency, throughput, detection with host memory, response times) was repeated on
1 December, jobs 7865 to 7869, with the server reserved for our jobs: each run was allowed the server's 208
processors, where the runs of 29 November were allowed 8 (the throughput job 32) and shared the server with another
user's job (`2026-11-29-host-memory/cotenancy.txt`). The paper does not use the repeat, and its records are not
included, except its processor run with 64-byte lines, which is `2026-12-01-processor-throughput`. It gave the same
detected shares on the four shapes and on both clocks (service time and response time). On the main challenge
(64-byte lines, 64 reads per round, 1,024 chains, service time), the median at a share of 1% was 8.04 times the
honest median (1.7736 ms against 0.2206 ms), against 8.16 on 29 November (1.7795 ms against 0.2181 ms).

## Rerunning a folder

The programs are in `code/measure-cost-law/`: the measurement programs in `code/measure-cost-law/mcl/` (for example
`code/measure-cost-law/mcl/detect.py`), the processor program in `code/measure-cost-law/cpu/`, the outside auditor in
`code/measure-cost-law/pi/auditor.py`, and the job scripts in `code/measure-cost-law/slurm/`.
`code/measure-cost-law/README.md` says how to set up the environment (`code/measure-cost-law/slurm/setup.sh`), how to
run the smoke job that gates the measurement jobs, and what that job checks.

### The command of a record

Below, each run folder has one **complete command**, run from `code/measure-cost-law/`. Given to the published
program, it yields exactly the arguments recorded in the run's `meta.json`. It names the settings that define the run,
and every other argument where it differs from the program's default. These are not templates. Only these placeholders
stand for values the job scripts choose and the public records leave out:

- `ADDRESS`: an IPv4 address of the GPU server that the auditor's node can reach;
- `TOKEN_FILE`, `RENDEZVOUS_FILE`: the session's pairing token (32 hexadecimal characters, mode 600) and rendezvous
  file. In a session run by hand, both sides get the same two files, on a file system both nodes see: the GPU
  server's program reads the token and writes its address and port into the rendezvous file once it listens, and the
  auditor waits for that file, then connects and sends the token;
- `OUT_DIR`: the folder where the auditor makes its session folder.

The commands are written `python3 -m ...`. For the programs on the GPU server, `python3` stands for the interpreter of
the environment that `code/measure-cost-law/slurm/setup.sh` made, `$MCL_VENV/bin/python` (by default
`$HOME/mcl-venv/bin/python`), the interpreter the job scripts use: `setup.sh` does not put it on the `PATH`, and a
bare `python3` need not be it. The processor runs (`cpu_route`, and `throughput` with `--routes cpu`) need no NVIDIA
GPU. The outside auditor needs neither a GPU nor that environment: it uses only Python's standard library, and its job
runs the auditor node's own `python3`.

A command reproduces a run's arguments and plan, not its challenges. Outside the outside-auditor sessions, the
programs on the GPU server draw their nonces from a range reserved by Slurm job number and by the run's order in the
job (`NonceRange` in `code/measure-cost-law/mcl/runlog.py`; outside Slurm the job number is 0). The record of that
range, `nonce_range`, was removed from the public `meta.json` because it named the job, the cluster and a path;
`results.csv` gives each launch's nonce index and nonce (for `latency`, whose `results.csv` has one row per read, it is
`launches.csv`: one nonce per launch, passed to the kernel). In the outside-auditor sessions the auditor chooses the
nonces: the auditor's commands below give the recorded seeds (`--nonce-seed`, `--schedule-seed`), and with them it
sends the recorded challenges. Keep these seeds to repeat a session's challenges.

Each program on the GPU server writes a new run folder under `experiments/measure-cost-law/` of the repository root
(`--out-root` names another); the auditor writes its session folder under `--out-dir`. `--numa-node near` binds the
program to the processor socket nearest the GPU and needs `numactl`, with one exception: a `throughput` run with the
processor route (`--routes cpu`) is not bound (its `numa.numa_bound` and `numa.program_binds` are false), and its
processor route uses the processors the job was given.

### Fresh Slurm runs

The job script named for each folder runs these commands on a Slurm cluster, and
`code/measure-cost-law/slurm/run_all.sh` submits it, from the repository root. A submission is a new repeat of the
experiment, not the record's commands: the programs reserve nonce ranges under the new job numbers, and the auditor's
job script derives the auditor's seeds from the GPU job's number (`--nonce-seed` is 16 x job + variant,
`--schedule-seed` 7 + variant), so a resubmission sends other challenges than the records. In `run_all.sh`'s
commands, `FEATURE` is the GPU nodes' feature and `SMOKE_JOB` the job number of a smoke job whose report passed. This
command submits one; its `--smoke-remote` adds the loopback steps that the outside-auditor jobs need:

```
bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --only smoke --smoke-remote
```

`AUDITOR_FEATURE` and `AUDITOR_PARTITION` are the outside auditor's node feature and partition. `run_all.sh` and the
jobs on the GPU server need the environment that `code/measure-cost-law/slurm/setup.sh` made; the auditor's job does
not use it (above). The `sbatch` options in `MCL_SBATCH_ARGS` (`--account=`, `--qos=`, `--reservation=`) go to every
job that `run_all.sh` submits, except that the auditor's job, on another node, is given no `--reservation=`. A job
script submitted by hand with `sbatch`, like the link stream's, does not read `MCL_SBATCH_ARGS`. A job script runs
every variant it lists, some of which are not in the folder.

The processors a run may use are set by the submission, not by the command. A job script asks for a number of
processors (`#SBATCH --cpus-per-task`), but a job given the whole server, with `--exclusive` or as in the link-stream
job below, is allowed every processor of the server that jobs can use (208 on ours), and `--numa-node near` then keeps
those of the GPU's socket (104). Three fields of `meta.json` say what a run had: `numa.allowed_cpu_count` (allowed to
the job), `numa.allowed_cpus_now` (left after the binding), and, for the programs with a gather pool (`link`,
`detect_batched`), `workers.workers`, one worker per processor left but the first. The request is recorded as
`workers.slurm_cpus_per_task`. Compare these fields with a rerun's before comparing its times: a gather pool on 32
processors has at most 31 workers, where the recorded gathers and batched fetches had 103.

| folder | the job script asks for | submitted | allowed | left after the binding | gather workers |
|---|---|---|---|---|---|
| `2026-11-29-latency`, `2026-11-29-host-memory`, `2026-12-01-neighbour-gpu` | 8 | without `--exclusive` | 8 | 8 | none |
| `2026-11-29-response-time` | 8 | without `--exclusive` | 8 | 8 (not bound) | none |
| `2026-11-29-throughput` | 32 | without `--exclusive` | 32 | 32 (the processor run: not bound) | none |
| `2026-12-01-processors`, `2026-12-01-processor-throughput` | every schedulable processor (208), which `run_all.sh --exclusive` asks for these jobs | with `--exclusive` | 208 | 208 (not bound) | none |
| `2026-12-02-gather`, `2026-12-02-batched` | 32 | with `--exclusive` | 208 | 104 | 103 |
| `2026-12-03-rebuild`, the `remote-*` runs of the outside-auditor folders | 8 | with `--exclusive` | 208 | 104 | none |
| `2026-12-04-link-stream` | 8 | directly with `sbatch`, while the server was reserved for our jobs | 208 | 104 | 103 (the `link` run) |

## Commands by folder

### `2026-11-29-latency`

Job `code/measure-cost-law/slurm/latency.sbatch` (it also measures 128- and 256-byte lines, not in this folder). The four folders of 29 November were one submission: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --only "smoke latency throughput detect chase"`. Hardware: two GPUs with peer access (the neighbour route reads device 1), 60 GiB of host memory that can be pinned, `numactl`.

```
latency-20261129T001536-gpu-server-j7826: python3 -m mcl.latency --line-bytes 64 --run-tag '' --numa-node near --routes hbm,host,peer --sizes 1GiB,8GiB,60GiB --clip-to 60GiB --reps 5 --peer-device 1
```

### `2026-11-29-throughput`

Job `code/measure-cost-law/slurm/throughput.sbatch`, in the submission of 29 November above, without `--exclusive`: the processor route used the job's 32 processors (`#SBATCH --cpus-per-task=32`), and its run (`--routes cpu`) is not bound to a socket. Hardware: two GPUs with peer access, 32 processors, 60 GiB of host memory that can be pinned, `numactl`.

```
throughput-20261129T001836-gpu-server-j7827: python3 -m mcl.throughput --line-bytes 64 --run-tag '' --numa-node near --routes hbm,host,peer --sizes 60GiB --fanout 1 --reps 3 --warmup 1 --peer-device 1
throughput-20261129T001948-gpu-server-j7827: python3 -m mcl.throughput --line-bytes 64 --run-tag '' --numa-node near --routes cpu --sizes 60GiB --fanout 1 --reps 3 --warmup 1 --peer-device 1
throughput-20261129T001956-gpu-server-j7827: python3 -m mcl.throughput --line-bytes 128 --run-tag '' --numa-node near --routes hbm,host,peer --sizes 60GiB --fanout 1 --reps 3 --warmup 1 --peer-device 1
```

### `2026-11-29-host-memory`

Jobs `code/measure-cost-law/slurm/detect_64.sbatch` and `code/measure-cost-law/slurm/detect_128.sbatch` (the group `detect`), in the submission of 29 November above. Hardware: one GPU, 60 GiB of host memory that can be pinned, `numactl`.

```
detect-20261129T002444-gpu-server-j7828-b64: python3 -m mcl.detect --line-bytes 64 --run-tag b64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect-20261129T002519-gpu-server-j7828-b64-nu8: python3 -m mcl.detect --line-bytes 64 --run-tag b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect-20261129T002551-gpu-server-j7829-b128: python3 -m mcl.detect --line-bytes 128 --run-tag b128 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect-20261129T002627-gpu-server-j7829-b128-nu8: python3 -m mcl.detect --line-bytes 128 --run-tag b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
```

### `2026-11-29-response-time`

Job `code/measure-cost-law/slurm/chase.sbatch`, in the submission of 29 November above. Hardware: one GPU.

```
chase-20261129T002659-gpu-server-j7830: python3 -m mcl.chase --line-bytes 64 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 50 --warmup 3
chase-20261129T002713-gpu-server-j7830: python3 -m mcl.chase --line-bytes 128 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 50 --warmup 3
chase-20261129T002734-gpu-server-j7830: python3 -m mcl.chase --line-bytes 256 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 50 --warmup 3
```

### `2026-12-01-neighbour-gpu`

Job `code/measure-cost-law/slurm/detect_peer.sbatch`: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --only detect_peer --smoke-passed SMOKE_JOB`. Hardware: two GPUs with peer access (devices 0 and 1 of the job), `numactl`. No host memory is pinned for the mirror, which is on device 1, though small buffers, such as the 64-byte answer slot, are pinned. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size.

```
detect-20261201T010609-gpu-server-j7856-peer-b64: python3 -m mcl.detect --line-bytes 64 --run-tag peer-b64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route peer --peer-device 1
detect-20261201T010618-gpu-server-j7856-peer-b64-nu8: python3 -m mcl.detect --line-bytes 64 --run-tag peer-b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route peer --peer-device 1
detect-20261201T010624-gpu-server-j7856-peer-b128: python3 -m mcl.detect --line-bytes 128 --run-tag peer-b128 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route peer --peer-device 1
detect-20261201T010633-gpu-server-j7856-peer-b128-nu8: python3 -m mcl.detect --line-bytes 128 --run-tag peer-b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route peer --peer-device 1
```

### `2026-12-01-processors`

Jobs `code/measure-cost-law/slurm/cpu_route_64.sbatch`, `code/measure-cost-law/slurm/cpu_route_128.sbatch` and `code/measure-cost-law/slurm/cpu_route_256.sbatch` (the group `cpu_route`): `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only cpu_route --smoke-passed SMOKE_JOB`. With `--exclusive`, `code/measure-cost-law/slurm/run_all.sh` gives these jobs every schedulable processor of the node (208 on our server), and the program uses all of them. Hardware: no GPU; the server's processors and 60 GiB of host memory.

```
cpu_route-20261201T011324-gpu-server-j7857: python3 -m mcl.cpu_route --line-bytes 64 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 10 --warmup 1
cpu_route-20261201T011414-gpu-server-j7858: python3 -m mcl.cpu_route --line-bytes 128 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 10 --warmup 1
cpu_route-20261201T011552-gpu-server-j7859: python3 -m mcl.cpu_route --line-bytes 256 --run-tag '' --size 60GiB --chains 1024,16384,131072 --rounds 64 --fanout 1,8,64 --reps 10 --warmup 1
```

### `2026-12-01-processor-throughput`

Job `code/measure-cost-law/slurm/throughput.sbatch`: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only throughput --smoke-passed SMOKE_JOB` (on 1 December it ran in a submission of `latency`, `throughput`, `detect` and `chase`; this folder holds its 64-byte processor run; the other runs of that submission are the repeat described above, not included). With `--exclusive` the job has every schedulable processor of the node (208), and this run (`--routes cpu`) is not bound to a socket. Hardware: the job's other runs need two GPUs with peer access; this run uses the processors and 60 GiB of host memory.

```
throughput-20261201T044203-gpu-server-j7866: python3 -m mcl.throughput --line-bytes 64 --run-tag '' --numa-node near --routes cpu --sizes 60GiB --fanout 1 --reps 3 --warmup 1 --peer-device 1
```

### `2026-12-02-gather`

Job `code/measure-cost-law/slurm/link.sbatch`: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only link --smoke-passed SMOKE_JOB`. The job script asks for 32 processors; with `--exclusive` the job was allowed 208, the binding left the 104 of the GPU's socket, and the gather pool had 103 workers (the table above). Hardware: one GPU, the whole server's processors, 60 GiB of host memory that can be pinned, `numactl`.

```
link-20261202T045346-gpu-server-j7999: python3 -m mcl.link --line-bytes 64 --run-tag '' --numa-node near --size 60GiB --reps 10 --warmup 2
```

### `2026-12-02-batched`

Jobs `code/measure-cost-law/slurm/detect_batched_64.sbatch` and `code/measure-cost-law/slurm/detect_batched_128.sbatch`, one per submission: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only detect_batched_64 --smoke-passed SMOKE_JOB`, then the same with `detect_batched_128`. The runs with 131,072 chains use 20 timed launches after 1 warm-up; the others use 100 after 3. The job scripts ask for 32 processors; with `--exclusive` each job was allowed 208, the binding left the 104 of the GPU's socket, and the gather pool had 103 workers (the table above). Hardware: one GPU, the whole server's processors, 60 GiB of host memory that can be pinned, `numactl`.

```
detect_batched-20261202T045756-gpu-server-j8000-b64: python3 -m mcl.detect_batched --line-bytes 64 --run-tag b64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect_batched-20261202T045910-gpu-server-j8000-b64-nu8: python3 -m mcl.detect_batched --line-bytes 64 --run-tag b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect_batched-20261202T050007-gpu-server-j8000-b64-large: python3 -m mcl.detect_batched --line-bytes 64 --run-tag b64-large --numa-node near --size 60GiB --chains 131072 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 20 --warmup 1
detect_batched-20261202T051116-gpu-server-j8001-b128: python3 -m mcl.detect_batched --line-bytes 128 --run-tag b128 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect_batched-20261202T051231-gpu-server-j8001-b128-nu8: python3 -m mcl.detect_batched --line-bytes 128 --run-tag b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 100 --warmup 3
detect_batched-20261202T051328-gpu-server-j8001-b128-large: python3 -m mcl.detect_batched --line-bytes 128 --run-tag b128-large --numa-node near --size 60GiB --chains 131072 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --reps 20 --warmup 1
```

### `2026-12-03-rebuild`

Job `code/measure-cost-law/slurm/detect_regen.sbatch`: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only detect_regen --smoke-passed SMOKE_JOB`. The grid has ten shares, from 0 to 0.9. Hardware: one GPU, `numactl`. No host memory is pinned for a mirror.

```
detect-20261203T012353-gpu-server-j8192-regen-b64: python3 -m mcl.detect --line-bytes 64 --run-tag regen-b64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route regen-pad --peer-device 1
detect-20261203T012410-gpu-server-j8192-regen-b64-nu8: python3 -m mcl.detect --line-bytes 64 --run-tag regen-b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route regen-pad --peer-device 1
detect-20261203T012421-gpu-server-j8192-regen-b128: python3 -m mcl.detect --line-bytes 128 --run-tag regen-b128 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route regen-pad --peer-device 1
detect-20261203T012442-gpu-server-j8192-regen-b128-nu8: python3 -m mcl.detect --line-bytes 128 --run-tag regen-b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --reps 100 --warmup 3 --slow-route regen-pad --peer-device 1
```

### `2026-12-03-outside-auditor-1-host`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION`. Host memory, polling off. Hardware: the GPU server (one GPU, 60 GiB of host memory that can be pinned, `numactl`) and a second node for the auditor (4 processors) that reaches it over TCP. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261203T012728-auditor-node-1-j8195-b64-nu64: python3 pi/auditor.py --nonce-seed 131104 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261203T013115-auditor-node-1-j8195-b64-nu8: python3 pi/auditor.py --nonce-seed 131105 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261203T013408-auditor-node-1-j8195-b128-nu64: python3 pi/auditor.py --nonce-seed 131106 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261203T013709-auditor-node-1-j8195-b128-nu8: python3 pi/auditor.py --nonce-seed 131107 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261203T012734-gpu-server-j8194-b64-nu64: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261203T013125-gpu-server-j8194-b64-nu8: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261203T013418-gpu-server-j8194-b128-nu64: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261203T013719-gpu-server-j8194-b128-nu8: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-2-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer`. Neighbouring GPU, polling off. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T020202-auditor-node-2-j8536-b64-nu64: python3 pi/auditor.py --nonce-seed 136560 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T020642-auditor-node-2-j8536-b64-nu8: python3 pi/auditor.py --nonce-seed 136561 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T021040-auditor-node-2-j8536-b128-nu64: python3 pi/auditor.py --nonce-seed 136562 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T021435-auditor-node-2-j8536-b128-nu8: python3 pi/auditor.py --nonce-seed 136563 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T020145-gpu-server-j8535-b64-nu64-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T020647-gpu-server-j8535-b64-nu8-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T021045-gpu-server-j8535-b128-nu64-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T021440-gpu-server-j8535-b128-nu8-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-3-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer --remote-spin`. Neighbouring GPU, polling on. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T022701-auditor-node-2-j8538-b64-nu64-spin: python3 pi/auditor.py --nonce-seed 136592 --schedule-seed 7 --tag b64-nu64-spin --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T023126-auditor-node-2-j8538-b64-nu8-spin: python3 pi/auditor.py --nonce-seed 136593 --schedule-seed 8 --tag b64-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T023514-auditor-node-2-j8538-b128-nu64-spin: python3 pi/auditor.py --nonce-seed 136594 --schedule-seed 9 --tag b128-nu64-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T023904-auditor-node-2-j8538-b128-nu8-spin: python3 pi/auditor.py --nonce-seed 136595 --schedule-seed 10 --tag b128-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T022648-gpu-server-j8537-b64-nu64-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T023131-gpu-server-j8537-b64-nu8-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T023519-gpu-server-j8537-b128-nu64-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T023909-gpu-server-j8537-b128-nu8-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-4-host`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-spin`. Host memory, polling on. Hardware: the GPU server (one GPU, 60 GiB of host memory that can be pinned, `numactl`) and a second node for the auditor (4 processors) that reaches it over TCP. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T024601-auditor-node-2-j8540-b64-nu64-spin: python3 pi/auditor.py --nonce-seed 136624 --schedule-seed 7 --tag b64-nu64-spin --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T024929-auditor-node-2-j8540-b64-nu8-spin: python3 pi/auditor.py --nonce-seed 136625 --schedule-seed 8 --tag b64-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T025221-auditor-node-2-j8540-b128-nu64-spin: python3 pi/auditor.py --nonce-seed 136626 --schedule-seed 9 --tag b128-nu64-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T025519-auditor-node-2-j8540-b128-nu8-spin: python3 pi/auditor.py --nonce-seed 136627 --schedule-seed 10 --tag b128-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T024556-gpu-server-j8539-b64-nu64-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T024938-gpu-server-j8539-b64-nu8-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T025230-gpu-server-j8539-b128-nu64-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T025528-gpu-server-j8539-b128-nu8-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-5-host`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION`. Host memory, polling off. Hardware: the GPU server (one GPU, 60 GiB of host memory that can be pinned, `numactl`) and a second node for the auditor (4 processors) that reaches it over TCP. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T030149-auditor-node-2-j8542-b64-nu64: python3 pi/auditor.py --nonce-seed 136656 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T030536-auditor-node-2-j8542-b64-nu8: python3 pi/auditor.py --nonce-seed 136657 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T030830-auditor-node-2-j8542-b128-nu64: python3 pi/auditor.py --nonce-seed 136658 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T031131-auditor-node-2-j8542-b128-nu8: python3 pi/auditor.py --nonce-seed 136659 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T030152-gpu-server-j8541-b64-nu64: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T030546-gpu-server-j8541-b64-nu8: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T030840-gpu-server-j8541-b128-nu64: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T031142-gpu-server-j8541-b128-nu8: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-6-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer`. Neighbouring GPU, polling off. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T071749-auditor-node-1-j8601-b64-nu64: python3 pi/auditor.py --nonce-seed 137600 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T072242-auditor-node-1-j8601-b64-nu8: python3 pi/auditor.py --nonce-seed 137601 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T072645-auditor-node-1-j8601-b128-nu64: python3 pi/auditor.py --nonce-seed 137602 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T073044-auditor-node-1-j8601-b128-nu8: python3 pi/auditor.py --nonce-seed 137603 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T071748-gpu-server-j8600-b64-nu64-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T072247-gpu-server-j8600-b64-nu8-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T072651-gpu-server-j8600-b128-nu64-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T073049-gpu-server-j8600-b128-nu8-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-7-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer --remote-spin`. Neighbouring GPU, polling on. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T073530-auditor-node-1-j8611-b64-nu64-spin: python3 pi/auditor.py --nonce-seed 137760 --schedule-seed 7 --tag b64-nu64-spin --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T073956-auditor-node-1-j8611-b64-nu8-spin: python3 pi/auditor.py --nonce-seed 137761 --schedule-seed 8 --tag b64-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T074344-auditor-node-1-j8611-b128-nu64-spin: python3 pi/auditor.py --nonce-seed 137762 --schedule-seed 9 --tag b128-nu64-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T074728-auditor-node-1-j8611-b128-nu8-spin: python3 pi/auditor.py --nonce-seed 137763 --schedule-seed 10 --tag b128-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T073527-gpu-server-j8610-b64-nu64-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T074000-gpu-server-j8610-b64-nu8-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T074349-gpu-server-j8610-b128-nu64-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T074732-gpu-server-j8610-b128-nu8-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-8-host`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-spin`. Host memory, polling on. Hardware: the GPU server (one GPU, 60 GiB of host memory that can be pinned, `numactl`) and a second node for the auditor (4 processors) that reaches it over TCP. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T075323-auditor-node-1-j8628-b64-nu64-spin: python3 pi/auditor.py --nonce-seed 138032 --schedule-seed 7 --tag b64-nu64-spin --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T075708-auditor-node-1-j8628-b64-nu8-spin: python3 pi/auditor.py --nonce-seed 138033 --schedule-seed 8 --tag b64-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T075956-auditor-node-1-j8628-b128-nu64-spin: python3 pi/auditor.py --nonce-seed 138034 --schedule-seed 9 --tag b128-nu64-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T080250-auditor-node-1-j8628-b128-nu8-spin: python3 pi/auditor.py --nonce-seed 138035 --schedule-seed 10 --tag b128-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T075330-gpu-server-j8627-b64-nu64-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T075718-gpu-server-j8627-b64-nu8-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T080005-gpu-server-j8627-b128-nu64-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T080259-gpu-server-j8627-b128-nu8-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-9-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer --remote-spin`. Neighbouring GPU, polling on. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T081629-auditor-node-1-j8638-b64-nu64-spin: python3 pi/auditor.py --nonce-seed 138192 --schedule-seed 7 --tag b64-nu64-spin --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T082047-auditor-node-1-j8638-b64-nu8-spin: python3 pi/auditor.py --nonce-seed 138193 --schedule-seed 8 --tag b64-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T082433-auditor-node-1-j8638-b128-nu64-spin: python3 pi/auditor.py --nonce-seed 138194 --schedule-seed 9 --tag b128-nu64-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T082818-auditor-node-1-j8638-b128-nu8-spin: python3 pi/auditor.py --nonce-seed 138195 --schedule-seed 10 --tag b128-nu8-spin --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --spin --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T081618-gpu-server-j8637-b64-nu64-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T082052-gpu-server-j8637-b64-nu8-peer-spin: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T082438-gpu-server-j8637-b128-nu64-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T082823-gpu-server-j8637-b128-nu8-peer-spin: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer-spin --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --spin --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-10-host`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION`. Host memory, polling off. Hardware: the GPU server (one GPU, 60 GiB of host memory that can be pinned, `numactl`) and a second node for the auditor (4 processors) that reaches it over TCP. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T083301-auditor-node-2-j8653-b64-nu64: python3 pi/auditor.py --nonce-seed 138432 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T083638-auditor-node-2-j8653-b64-nu8: python3 pi/auditor.py --nonce-seed 138433 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T083929-auditor-node-2-j8653-b128-nu64: python3 pi/auditor.py --nonce-seed 138434 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T084229-auditor-node-2-j8653-b128-nu8: python3 pi/auditor.py --nonce-seed 138435 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T083257-gpu-server-j8652-b64-nu64: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T083647-gpu-server-j8652-b64-nu8: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T083940-gpu-server-j8652-b128-nu64: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T084239-gpu-server-j8652-b128-nu8: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8 --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1 --warmup 5 --slow-route host --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 300.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-outside-auditor-11-neighbour`

Jobs `code/measure-cost-law/slurm/remote.sbatch` (the GPU server) and `code/measure-cost-law/slurm/remote_auditor.sbatch` (the auditor, started after the GPU job), submitted together: `bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE --exclusive --only remote --smoke-passed SMOKE_JOB --auditor-constraint AUDITOR_FEATURE --auditor-partition AUDITOR_PARTITION --remote-route peer`. Neighbouring GPU, polling off. Hardware: the GPU server (two GPUs with peer access, `numactl`; no host memory is pinned for the mirror, which is on the neighbouring GPU, though small buffers, such as the 64-byte answer slot, are pinned) and a second node for the auditor (4 processors) that reaches it over TCP. The submission still needs a smoke job that pinned 60 GiB of host memory: `run_all.sh --host-size` (60 GiB by default, given to the jobs as `MCL_HOST_SIZE`) sets both the mirror's size (`--size 60GiB`) and what `--smoke-passed` accepts, a smoke job whose report passed and whose pin probe pinned at least that size. The auditor's commands give the recorded seeds. The job script derives the nonce seed from the GPU job's number (16 x job + variant), so a resubmission draws other nonces; these commands send the recorded ones.

```
auditor-20261204T084659-auditor-node-1-j8661-b64-nu64: python3 pi/auditor.py --nonce-seed 138560 --schedule-seed 7 --tag b64-nu64 --pings 2000 --pings-after 500 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T085130-auditor-node-1-j8661-b64-nu8: python3 pi/auditor.py --nonce-seed 138561 --schedule-seed 8 --tag b64-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T085524-auditor-node-1-j8661-b128-nu64: python3 pi/auditor.py --nonce-seed 138562 --schedule-seed 9 --tag b128-nu64 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
auditor-20261204T085916-auditor-node-1-j8661-b128-nu8: python3 pi/auditor.py --nonce-seed 138563 --schedule-seed 10 --tag b128-nu8 --pings 500 --pings-after 0 --p-grid 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --blocks-per-p 4 --challenges-per-block 100 --gap-ms 50.0 --connect-timeout-s 300.0 --rendezvous RENDEZVOUS_FILE --token-file TOKEN_FILE --out-dir OUT_DIR
remote-20261204T084643-gpu-server-j8660-b64-nu64-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 600.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T085135-gpu-server-j8660-b64-nu8-peer: python3 -m mcl.remote --line-bytes 64 --run-tag b64-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T085529-gpu-server-j8660-b128-nu64-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu64-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 64 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
remote-20261204T085922-gpu-server-j8660-b128-nu8-peer: python3 -m mcl.remote --line-bytes 128 --run-tag b128-nu8-peer --numa-node near --size 60GiB --chains 1024 --rounds 64 --fanout 8 --p 0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9 --warmup 5 --slow-route peer --peer-device 1 --rendezvous-file RENDEZVOUS_FILE --accept-timeout-s 300.0 --max-session-s 600.0 --listen ADDRESS:auto --token-file TOKEN_FILE
```

### `2026-12-04-link-stream`

Job `code/measure-cost-law/slurm/linkpool.sbatch`, submitted directly and not gated by a smoke job: `sbatch --constraint=FEATURE code/measure-cost-law/slurm/linkpool.sbatch --guard 64`, from the repository root. The job runs the `linkpool` command, then the `link` command. `--guard 64` leaves 64 of the ring's 128 windows readable; the program's default (16) would leave 112. The job script asks for 8 processors, but the recorded job, submitted while the server was reserved for our jobs, was allowed 208; the binding left 104, and the `link` run's gather pool had 103 workers (the table above). To match them, give the job the whole server (`sbatch --exclusive ...`). Hardware: one GPU, 60 GiB of host memory that can be pinned for the pool, `numactl`.

```
link-20261204T014652-gpu-server-j8534-lp-link: python3 -m mcl.link --line-bytes 64 --run-tag lp-link --numa-node near --size 4GiB --line-sizes 64 --lines 1024 --threads 1 --chunk-bytes 64KiB --streams 1 --bulk-sizes 32MiB,1GiB --bulk-streams 1 --reps 10 --warmup 2
linkpool-20261204T014538-gpu-server-j8534-lp: python3 -m mcl.linkpool --line-bytes 64 --run-tag lp --numa-node near --pool-size 60GiB --region-size 60GiB --guard 64 --chains 1024 --rounds 64 --reps 100 --warmup 3
```

`2026-12-03-sash-rebuild-benchmark` is SASH's own benchmark: its README gives the command and the commit.
