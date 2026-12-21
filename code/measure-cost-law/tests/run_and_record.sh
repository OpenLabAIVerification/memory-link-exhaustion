#!/bin/bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$CODE/../.." && pwd)"
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
BASE="$ROOT/experiments/measure-cost-law/local-tests/$(date +%Y%m%d)-$(git -C "$ROOT" rev-parse --short HEAD)"
mkdir -p "$(dirname "$BASE")"
OUT="$BASE"
n=1
until mkdir "$OUT" 2>/dev/null; do
    n=$((n + 1))
    OUT="$BASE-$n"
    [ $n -lt 1000 ] || { echo "cannot find a free record directory" >&2; exit 2; }
done
{
    echo "command: cd code/measure-cost-law && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v"
    echo "commit: $COMMIT"
    echo "uncommitted paths under code/: $(git -C "$ROOT" status --porcelain -- code | wc -l | tr -d ' ')"
    echo "date: $(date +%Y-%m-%dT%H:%M:%S%z)"
    echo "host: $(hostname) $(uname -srm)"
    echo "python: $(python3 --version 2>&1) ($(command -v python3))"
    echo "cc: $(cc --version 2>&1 | head -1)"
    echo "c++: $(c++ --version 2>&1 | head -1)"
    echo "seeds: fixed in the test code. No GPU, no CuPy, no Slurm: GPU paths run against"
    echo "tests/fakegpu; Slurm scripts against stub sbatch/sinfo/squeue/sacct (tests/test_slurm.py)."
} > "$OUT/environment.txt"
(cd "$CODE" && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v) > "$OUT/test-output.txt" 2>&1
rc=$?
echo "exit status: $rc" >> "$OUT/environment.txt"
tail -3 "$OUT/test-output.txt"
echo "recorded in $OUT"
exit $rc
