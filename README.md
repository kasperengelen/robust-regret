# robust-regret

## Introduction

This repository contains the code accompanying the AAAI 2027 submission
*"Adaptive Policy Portfolios for Robust Markov Decision Processes"* (authors omitted for double-blind review). It builds a
portfolio of candidate policies and validates it for
parametric Markov decision processes.

**To reproduce the results, follow "Review preparation" below.** For a
detailed description of the code itself, see `DOCUMENTATION.md`.

## Review preparation

Pick **Option A** (Docker -- nothing to install but Docker) or **Option B**
(local -- needs Python 3.13 and `uv`). Then, optionally, check the install
and do a short trial run. After that, go to "Small review".

### Option A: Docker (recommended)

1. Get the code and enter it. Either unzip the supplied archive:

   ```bash
   unzip robust-regret.zip
   cd robust-regret
   ```

   or clone the repository instead:

   ```bash
   git clone <repository-url> robust-regret
   cd robust-regret
   ```

2. Build the image. This takes several minutes and installs every
   dependency (including `stormpy`) inside the image:

   ```bash
   docker build -t robust-regret .
   ```

3. Start the container. This drops you into a shell inside the repository
   and prints a banner with example commands. The `-v` option is what makes
   results readable on your own machine, under `./working_dir`, after the
   container exits:

   ```bash
   docker run -it --rm -v "$(pwd)/working_dir:/app/working_dir" robust-regret
   ```

4. Confirm the environment is ready. This already ran when the image was
   built, so it should report that there is nothing to install:

   ```bash
   uv sync --frozen
   ```

You are now ready. Every command in the sections below is typed inside this
container shell.

### Option B: local install

1. Install the prerequisites: Python >= 3.13 and [uv](https://docs.astral.sh/uv/).

    UV installation on Ubuntu or macOS:
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2. Get the code and enter it. Either unzip the supplied archive:

   ```bash
   unzip robust-regret.zip
   cd robust-regret
   ```

   or clone the repository instead:

   ```bash
   git clone <repository-url> robust-regret
   cd robust-regret
   ```

3. Install all dependencies into a local virtual environment:

   ```bash
   uv sync
   ```

4. Optionally, activate the virtual environment (on Linux or macOS):

   ```bash
   source .venv/bin/activate
   ```

   On Windows, run `.venv\Scripts\activate` instead. This is not required:
   the commands below use `uv run`, which uses the environment without
   activating it.

You are now ready. Every command in the sections below should be issued in this
directory.

### Optional: check the install (~4 minutes)

```bash
uv run pytest
```

A successful run ends with `471 passed, 32 skipped`.

This default run skips the tests marked `big`, which exercise the large
benchmarks (`data-center-climate` and the large UAV sizes) and are slow. To
run **all** tests, including those, pass `--run-big-benchmarks`:

```bash
uv run pytest --run-big-benchmarks
```

### Optional: trial run (~14 minutes)

A tiny benchmark that exercises the whole pipeline, to confirm everything
works before committing hours of compute:

```bash
DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 coin-toss
```

Here `6` is the number of parallel worker processes -- raise or lower it to
match your machine, wall time scales roughly inversely. `WATCH=1` shows live
progress bars, `DO_UCB=1` includes the online bandit (UCB) stage. The run
ends with a `=== timings ===` table.

See "Output files" below -- for this run, under
`working_dir/results/coin-toss/`.

## Small review

**If you only run one thing, run this.** It reproduces the smallest of the
paper's UAV benchmarks in **~24 minutes** (at 6 worker processes):

```bash
DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-small
```

`SPARSE=1` selects the sparse model representation, which the UAV
benchmarks require.

See "Output files" below -- for this run, under
`working_dir/results/uav-small/`.

## Full review

These three runs reproduce the paper's benchmarks. Together they take about
**6.5 hours** at 6 worker processes; run them one after another. They are
listed cheapest first.

| Benchmark | Command | Wall time (6 workers) |
|---|---|---|
| `uav-medium` | `DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-medium` | ~32m 43s |
| `uav-large` | `DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-large` | ~2h 6m 21s |
| `data-center-climate` | `DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 data-center-climate` | ~3h 36m 48s |

If your time budget is tight, set `DO_UCB=0` instead of `DO_UCB=1`: this
skips the online bandit (UCB) stage, which accounts for the bulk of the
running time.

See "Output files" below -- for these runs, under
- `working_dir/results/uav-medium/`, 
- `working_dir/results/uav-large/`, and
- `working_dir/results/data-center-climate/`.

## Benchmark commands

`coin-toss`

```bash
DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 coin-toss
```

`uav-small`

```bash
DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-small
```

`uav-medium`

```bash
DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-medium
```

`uav-large`

```bash
DO_UCB=1 WATCH=1 SPARSE=1 ./scripts/run_experiment.sh 6 uav-large
```

`data-center-climate`

```bash
DO_UCB=1 WATCH=1 ./scripts/run_experiment.sh 6 data-center-climate
```

## Output files

Every run writes to `working_dir/results/<benchmark>/`. The files are:

- `aggregate-results/summary.txt` -- main results table: maximum regret per
  portfolio size K and seed, with the average per K. The portfolios are
  built by clustering the candidate policies (K-means, one portfolio per K
  and seed). The first row gives the maximum regret of the minimax single
  policy, averaged over the seeds
- `aggregate-results/summary.tex` -- the same table, as LaTeX
- `aggregate-results/summary.h5` -- the same table, as raw HDF5 data
- `aggregate-results/benchmark_info.txt` -- model size: states, actions,
  total number of policies, reward bounds
- `aggregate-results/minimax_single_policy.txt` -- grid regret of the best
  single candidate policy (the minimax policy), then its empirical maximum
  regret per seed and the average over the seeds
- `aggregate-results/ranked_summary.txt` -- the ranked portfolios: the K
  candidates with the lowest grid worst-case regret. It gives the ranks, the
  candidates skipped as duplicates, and the maximum regret per K and seed
  with the average per K. The K=1 row is the minimax policy. **Not part of
  the submission's results: ignore this file**
- `aggregate-results/ranked_summary.tex` -- the ranked table, as LaTeX.
  **Ignore it too**
- `aggregate-results/plots/pickup/` -- UCB "fraction of runs with correct recommendation" curves (PDF)
- `aggregate-results/plots/regret/` -- UCB regret curves (PDF)
- `aggregate-results/plots/regret_range/` -- UCB regret-range curves (PDF)
- `timings/timings.txt` -- wall-clock and CPU seconds per pipeline stage
- `timings/timings.tex` -- the same table, as LaTeX
- `timings/timings.h5` -- the same table, as raw HDF5 data
- `configuration.json` -- the sweep parameters the run used
- `env_vars.txt` -- the options the run was launched with
- `logs/<stage>.log` -- output of each stage's workers (written when
  `WATCH=1`)

The three `plots/` directories are only written when the run includes the
UCB stage (`DO_UCB=1`). `DOCUMENTATION.md` explains what the numbers mean.

To compare benchmarks, run `scripts/merge_results.py` by hand after the runs
(see `DOCUMENTATION.md`). It writes two files to `working_dir/results/`, not
to a benchmark directory:

- `merged_summary.csv` -- the summary tables of all given benchmarks side by
  side, with the minimax row first
- `merged_summary.tex` -- the same table, as LaTeX
- `merged_ranked_summary.csv` -- the ranked portfolios of all given
  benchmarks: one row per K, one column per benchmark. **Not part of the
  submission's results: ignore this file**
- `merged_ranked_summary.tex` -- the same table, as LaTeX. **Ignore it too**
