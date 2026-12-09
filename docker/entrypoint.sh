#!/usr/bin/env bash
set -euo pipefail

cat <<'BANNER'
================================================================================
 robust-regret reproducibility container
================================================================================

Filesystem mapping:
  Every pipeline stage writes results and caches under ./working_dir
  (relative to /app, this container's repo checkout). Bind-mount a host
  directory there to keep everything after the container exits, e.g. from
  the host:

      docker run -it --rm -v "$(pwd)/working_dir:/app/working_dir" robust-regret

Running an experiment:
      ./scripts/run_experiment.sh <threads> <benchmark>

  Example commands (replace <threads> with your worker-process count, e.g. 4 or 6;
  wall times below are measured at 6 threads and scale inversely
  with <threads>):

      DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-small             # ~24m 18s
      DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-medium            # ~32m 43s
      DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-large             # ~2h 6m 21s
      DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 data-center-climate            # ~3h 36m 48s

  Also available -- a small toy benchmark, useful as a quick sanity check:

      DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 coin-toss                    # ~14m 25s

  WARNING: every command above runs the online UCB evaluation stage,
  which replays every candidate policy and can take a long time -- this is
  most pronounced for uav-large. Budget accordingly. UCB can be disabled
  with `DO_UCB=0`.

Running tests:
      uv run pytest

================================================================================
BANNER

exec bash
