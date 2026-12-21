# net: the network delay between an outside auditor and the GPU node

The paper's outside auditor times challenges over the network, so its deadline depends on the network delay and its
spread. These programs measure only the network: one process (the *auditor*) sends small messages to another (the
*echo side*, placed where the GPU job runs), which echoes each at once. No GPU is used.

Python 3.6 or later, standard library only. The job scripts use `python3` (`NET_PYTHON` names another). The checkout
must be on a file system that both nodes share: the run directory is where the two sides meet.

## Run it (on the login node, from the repository root)

```bash
bash code/measure-cost-law/net/run.sh loopback                               # one job, through 127.0.0.1
bash code/measure-cost-law/net/run.sh login                                  # the auditor on the login node
bash code/measure-cost-law/net/run.sh cluster --auditor-constraint FEATURE   # two jobs on two nodes
bash code/measure-cost-law/net/run.sh cluster --auditor-node NODE            # the auditor on a named node
```

Each command prints the job ids, the run directory (`experiments/net-delay/runs/<UTC time>-<mode>[-<label>]`) and
the logs. When the jobs are done:

```bash
python3 code/measure-cost-law/net/report.py experiments/net-delay/runs --out OUT_DIR
```

`run.sh --help` lists the options (`--proto udp`, `--direction e2a`, `--n`, `--seed`, `--mean-gap-ms`, `--wait`,
`--echo-constraint`, `--echo-node`, `--run-dir`, `--label`). `loopback --here` runs on the current machine without
Slurm. The settings of the cluster (`MCL_GPU_FEATURE`, `MCL_AUDITOR_PARTITIONS`, `MCL_EXCLUDE_NODES`,
`MCL_REFUSED_NODES`) are described in `../README.md`, *Settings*; `MCL_SBATCH_ARGS` and `MCL_AUDITOR_SBATCH_ARGS`
pass `--account=`, `--qos=` and `--reservation=` to the jobs.

## What runs

| File | Role |
|---|---|
| `echo.py` | the echo side: waits for one peer and echoes each message unchanged |
| `auditor.py` | sends N messages (payloads of 16 B and 64 B in alternating blocks of 100, exponential gaps, mean 20 ms) over one TCP connection with `TCP_NODELAY`, or over UDP, and records each round trip |
| `report.py` | run directories in, tables out; every summary is recomputed from the raw CSV |
| `netlib.py` | messages, rendezvous, sockets, host facts, statistics |
| `echo.sbatch`, `auditor.sbatch`, `loopback.sbatch`, `common.sh`, `run.sh` | the Slurm side |

A message is a sequence number (u32), a nonce (u64) and its size (u16), big endian, padded to its size. An echo
counts only if every byte equals what was sent. One message is on the wire at a time.

The listening side picks a free port in 20000-29999 and writes `HOST PORT` to `<run dir>/endpoint.txt`; the other
side waits for the file and connects. `run.sh` writes a fresh random token to `<run dir>/token.txt`; the connecting
side sends it first, and the listening side serves no other peer. In the `cluster` and `login` modes the auditor
refuses to measure when the echo side is on its own node.

## Output (in the run directory)

| File | Content |
|---|---|
| `rtt.csv` | one row per message: `seq, nonce, size, t_send_ns, t_recv_ns, rtt_ns, ok` (the auditor's monotonic clock) |
| `meta.json` | the auditor's host facts, mode, protocol, direction, addresses, seed, counts |
| `summary.json` | per payload: n, min, p1, median, p99, p99.9 and max of the round-trip time |
| `echo-log.csv`, `echo-meta.json` | the echo side's receive times and host facts |

Percentiles are nearest rank, so each is a measured value. `report.py` also gives, per run and payload, the
false-alarm rate of a deadline at the honest p99 and p99.9, in sample and out of sample (the deadline from one half
of the run, counted on the other).

Exit status: 0 ok; 3 an echo differed from its message; 5 incomplete; 6 refused before measuring; 128 + n a signal.

## Tests

```bash
cd code/measure-cost-law && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_net_*.py' -v
```

On localhost only, with a stand-in `sbatch`; they are part of the whole suite too.

## Limits

- The round-trip time includes two Python processes and the kernel's network stack; `loopback` is the floor to
  compare with. No one-way delay is measured.
- Raw data are written at the end of a run (and on SIGTERM), so a `SIGKILL` of the auditor loses the run.
