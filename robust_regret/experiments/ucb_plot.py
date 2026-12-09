"""
MIT License

Copyright (c) 2026 Kasper Engelen, Sebastian Junges, Marnix Suilen, Guillermo A.
Pérez.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the “Software”), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import argparse
from pathlib import Path

import numpy as np

from robust_regret.experiments._cli import add_benchmark_arg
from robust_regret.experiments.config import (
    AGGREGATE_RESULTS_STAGE,
    PORTFOLIO_EVAL_UCB_STAGE,
    UCB_MIN_PORTFOLIO_SIZE,
    UCB_PLOT_STAGE,
    build_task_grid,
    experiment_config_path,
    read_experiment_config,
    stage_dir,
    ucb_result_path,
)
from robust_regret.experiments.results import PortfolioUCBEvalResult, read_ucb_result
from robust_regret.timing import StageTimer

_Color = str | tuple[float, float, float, float]
_SeriesTuple = tuple[str, _Color, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

_UCB_MODE_STYLE = {
    "UCB": ("Pulled correct", "tab:blue"),
    "LCB": ("Recomm. correct", "tab:orange"),
}

_UCB_REGRET_MODE_STYLE = {
    "UCB": ("Played regret", "tab:blue"),
    "LCB": ("Recomm. regret", "tab:orange"),
}

_REGRET_Y_LABEL = "Normalized regret vs. best portfolio arm"

_UCB_RANGE_REGRET_MODE_STYLE = {
    "UCB": ("Played regret (range)", "tab:blue"),
    "LCB": ("Recomm. regret (range)", "tab:orange"),
}

_RANGE_REGRET_Y_LABEL = "Regret (best and worst policy)"

_UCB_PICKUP_PLOT_POINTS = 400


def _log_bin_edges(length: int, num_bins: int) -> np.ndarray:
    raw = np.geomspace(1, length + 1, num_bins + 1)
    raw[0] = 0.0
    raw[-1] = float(length)
    return np.unique(raw.astype(int))


def _log_bin_reduce(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    reduced = np.empty((values.shape[0], len(edges) - 1))
    for i in range(len(edges) - 1):
        reduced[:, i] = values[:, edges[i] : edges[i + 1]].mean(axis=1)
    return reduced


def _pickup_mean_band(
    seed_results: list[PortfolioUCBEvalResult],
    mode: str,
    max_len: int,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pooled_numerator = np.zeros(max_len)
    pooled_num_samples = 0
    for result in seed_results:
        counter = result.pulled_correct if mode == "UCB" else result.recommended_correct
        length = counter.shape[0]
        numerator = counter + result.total_deployed_correct - result.deployed_at_active
        pooled_numerator[:length] += numerator
        if length < max_len:
            pooled_numerator[length:] += result.total_deployed_correct
        pooled_num_samples += result.ucb_num_samples

    binned_numerator = _log_bin_reduce(pooled_numerator[None, :], edges)[0]
    p = binned_numerator / pooled_num_samples
    se = np.sqrt(np.clip(p * (1 - p), 0.0, None) / pooled_num_samples)
    mean = 100 * p
    lower = 100 * np.clip(p - se, 0.0, 1.0)
    upper = 100 * np.clip(p + se, 0.0, 1.0)
    return mean, lower, upper


def _pickup_regret_mean_band(
    seed_results: list[PortfolioUCBEvalResult],
    mode: str,
    max_len: int,
    edges: np.ndarray,
    metric: str = "best",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pooled_s1 = np.zeros(max_len)
    pooled_s2 = np.zeros(max_len)
    pooled_num_samples = 0
    prefix = "pulled" if mode == "UCB" else "recommended"
    for result in seed_results:
        sum_ = getattr(result, f"{prefix}_regret_vs_{metric}_sum")
        sq_sum = getattr(result, f"{prefix}_regret_vs_{metric}_sq_sum")
        length = sum_.shape[0]
        numerator1 = (
            sum_
            + getattr(result, f"total_deployed_regret_vs_{metric}_sum")
            - getattr(result, f"deployed_regret_vs_{metric}_over_active_sum")
        )
        numerator2 = (
            sq_sum
            + getattr(result, f"total_deployed_regret_vs_{metric}_sq_sum")
            - getattr(result, f"deployed_regret_vs_{metric}_sq_over_active_sum")
        )
        pooled_s1[:length] += numerator1
        pooled_s2[:length] += numerator2
        if length < max_len:
            pooled_s1[length:] += getattr(result, f"total_deployed_regret_vs_{metric}_sum")
            pooled_s2[length:] += getattr(result, f"total_deployed_regret_vs_{metric}_sq_sum")
        pooled_num_samples += result.ucb_num_samples

    binned_s1 = _log_bin_reduce(pooled_s1[None, :], edges)[0]
    binned_s2 = _log_bin_reduce(pooled_s2[None, :], edges)[0]
    mean = binned_s1 / pooled_num_samples
    var = binned_s2 / pooled_num_samples - mean**2
    se = np.sqrt(np.clip(var, 0.0, None) / pooled_num_samples)
    lower = np.clip(mean - se, 0.0, 1.0)
    upper = np.clip(mean + se, 0.0, 1.0)
    return mean, lower, upper


_COMPACT_FIGSIZE = (3, 3)
_BIG_FIGSIZE = (6.5, 6.5)
_BIG_FONT_SCALE = _BIG_FIGSIZE[0] / _COMPACT_FIGSIZE[0]


def _scaled_font_size(base: str, scale: float) -> float:
    import matplotlib.font_manager as fm

    return fm.FontProperties(size=base).get_size_in_points() * scale


def _autoscale_y_limits(
    series: list[_SeriesTuple],
) -> tuple[float, float]:
    data_max = max((float(np.max(upper)) for *_, upper in series), default=1.0)
    pad = 0.02 * max(data_max, 1e-9)
    return (-pad, data_max + pad)


def _save_ucb_pickup_figure(
    series: list[_SeriesTuple],
    xscale: str,
    out_path: Path,
    big: bool = False,
    y_label: str = "% of correct samples",
    y_limits: tuple[float, float] | None = (-2, 102),
) -> None:
    import matplotlib.pyplot as plt

    figsize = _BIG_FIGSIZE if big else _COMPACT_FIGSIZE
    label_size = _scaled_font_size("small", _BIG_FONT_SCALE) if big else "small"
    legend_size = _scaled_font_size("x-small", _BIG_FONT_SCALE) if big else "x-small"
    linewidth = plt.rcParams["lines.linewidth"] * _BIG_FONT_SCALE if big else None

    fig, ax = plt.subplots(figsize=figsize)
    for label, color, pulls, mean, lower, upper in series:
        ax.plot(pulls, mean, label=label, color=color, rasterized=True, linewidth=linewidth)
        ax.fill_between(pulls, lower, upper, alpha=0.2, color=color, rasterized=True)

    ax.set_xscale(xscale)
    ax.set_xlabel("Number of iterations", fontsize=label_size)
    ax.set_ylabel(y_label, fontsize=label_size)
    ax.set_ylim(*(y_limits if y_limits is not None else _autoscale_y_limits(series)))
    ax.tick_params(axis="both", labelsize=label_size)
    ax.legend(fontsize=legend_size)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


def _save_ucb_pickup_figures(
    series: list[_SeriesTuple],
    xscale: str,
    out_path: Path,
    y_label: str = "% of correct samples",
    y_limits: tuple[float, float] | None = (-2, 102),
) -> list[Path]:
    big_path = out_path.with_stem(out_path.stem + "_big")
    _save_ucb_pickup_figure(
        series=series,
        xscale=xscale,
        out_path=out_path,
        big=False,
        y_label=y_label,
        y_limits=y_limits,
    )
    _save_ucb_pickup_figure(
        series=series,
        xscale=xscale,
        out_path=big_path,
        big=True,
        y_label=y_label,
        y_limits=y_limits,
    )
    return [out_path, big_path]


_ALL_K_CMAP_RANGE = (0.0, 0.85)


def _k_gradient_colors(num_k: int) -> list[tuple[float, float, float, float]]:
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    low, high = _ALL_K_CMAP_RANGE
    if num_k == 1:
        return [cmap(low)]
    return [cmap(low + (high - low) * i / (num_k - 1)) for i in range(num_k)]


def ucb_plot(benchmark_name: str, xscale: str) -> None:
    import matplotlib

    matplotlib.use("Agg")

    config = read_experiment_config(experiment_config_path(benchmark_name))
    ucb_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_UCB_STAGE)
    agg_dir = stage_dir(benchmark_name, AGGREGATE_RESULTS_STAGE)
    pickup_dir = agg_dir / "plots" / "pickup"
    regret_dir = agg_dir / "plots" / "regret"
    regret_range_dir = agg_dir / "plots" / "regret_range"

    with StageTimer(stage_dir(benchmark_name, UCB_PLOT_STAGE), "ucb-plot"):
        ucb_tasks = build_task_grid(benchmark_name, min_k=UCB_MIN_PORTFOLIO_SIZE)
        plotted_sizes = tuple(dict.fromkeys(k for k, _seed in ucb_tasks))

        k_colors = dict(
            zip(
                plotted_sizes,
                _k_gradient_colors(len(plotted_sizes)),
                strict=True,
            )
        )
        AllKSeries = list[_SeriesTuple]
        all_k_series: dict[str, AllKSeries] = {mode: [] for mode in _UCB_MODE_STYLE}
        all_k_regret_series: dict[str, AllKSeries] = {mode: [] for mode in _UCB_REGRET_MODE_STYLE}
        all_k_range_regret_series: dict[str, AllKSeries] = {
            mode: [] for mode in _UCB_RANGE_REGRET_MODE_STYLE
        }

        for k in plotted_sizes:
            seed_results: list[PortfolioUCBEvalResult] = []
            missing: list[int] = []
            for seed in config.seeds:
                path = ucb_result_path(ucb_stage_dir, k, seed)
                if not path.exists():
                    missing.append(seed)
                    continue
                seed_results.append(read_ucb_result(path))
            if missing:
                print(f"ucb-plot K={k}: missing seed(s) {missing}")
            if not seed_results:
                print(f"ucb-plot K={k}: no portfolio-eval-ucb results found; skipping")
                continue

            max_len = max(result.active.shape[0] for result in seed_results)
            edges = _log_bin_edges(max_len, _UCB_PICKUP_PLOT_POINTS)
            pulls = edges[1:]

            stats = {
                mode: _pickup_mean_band(seed_results, mode, max_len, edges)
                for mode in _UCB_MODE_STYLE
            }
            regret_stats = {
                mode: _pickup_regret_mean_band(seed_results, mode, max_len, edges)
                for mode in _UCB_REGRET_MODE_STYLE
            }
            range_regret_stats = {
                mode: _pickup_regret_mean_band(seed_results, mode, max_len, edges, metric="range")
                for mode in _UCB_RANGE_REGRET_MODE_STYLE
            }

            written: list[Path] = []

            combined_path = pickup_dir / f"ucb_pickup_K{k}.pdf"
            written += _save_ucb_pickup_figures(
                series=[
                    (arm_label, color, pulls, *stats[mode])
                    for mode, (arm_label, color) in _UCB_MODE_STYLE.items()
                ],
                xscale=xscale,
                out_path=combined_path,
            )

            for mode, (arm_label, color) in _UCB_MODE_STYLE.items():
                mode_path = pickup_dir / f"ucb_pickup_K{k}_{mode}.pdf"
                written += _save_ucb_pickup_figures(
                    series=[(arm_label, color, pulls, *stats[mode])],
                    xscale=xscale,
                    out_path=mode_path,
                )

            for mode in _UCB_MODE_STYLE:
                all_k_series[mode].append((f"K={k}", k_colors[k], pulls, *stats[mode]))

            regret_combined_path = regret_dir / f"ucb_regret_K{k}.pdf"
            written += _save_ucb_pickup_figures(
                series=[
                    (arm_label, color, pulls, *regret_stats[mode])
                    for mode, (arm_label, color) in _UCB_REGRET_MODE_STYLE.items()
                ],
                xscale=xscale,
                out_path=regret_combined_path,
                y_label=_REGRET_Y_LABEL,
                y_limits=None,
            )

            for mode, (arm_label, color) in _UCB_REGRET_MODE_STYLE.items():
                regret_mode_path = regret_dir / f"ucb_regret_K{k}_{mode}.pdf"
                written += _save_ucb_pickup_figures(
                    series=[(arm_label, color, pulls, *regret_stats[mode])],
                    xscale=xscale,
                    out_path=regret_mode_path,
                    y_label=_REGRET_Y_LABEL,
                    y_limits=None,
                )

            for mode in _UCB_REGRET_MODE_STYLE:
                all_k_regret_series[mode].append(
                    (f"K={k}", k_colors[k], pulls, *regret_stats[mode])
                )

            range_regret_combined_path = regret_range_dir / f"ucb_regret_range_K{k}.pdf"
            written += _save_ucb_pickup_figures(
                series=[
                    (arm_label, color, pulls, *range_regret_stats[mode])
                    for mode, (arm_label, color) in _UCB_RANGE_REGRET_MODE_STYLE.items()
                ],
                xscale=xscale,
                out_path=range_regret_combined_path,
                y_label=_RANGE_REGRET_Y_LABEL,
                y_limits=None,
            )

            for mode, (arm_label, color) in _UCB_RANGE_REGRET_MODE_STYLE.items():
                range_regret_mode_path = regret_range_dir / f"ucb_regret_range_K{k}_{mode}.pdf"
                written += _save_ucb_pickup_figures(
                    series=[(arm_label, color, pulls, *range_regret_stats[mode])],
                    xscale=xscale,
                    out_path=range_regret_mode_path,
                    y_label=_RANGE_REGRET_Y_LABEL,
                    y_limits=None,
                )

            for mode in _UCB_RANGE_REGRET_MODE_STYLE:
                all_k_range_regret_series[mode].append(
                    (f"K={k}", k_colors[k], pulls, *range_regret_stats[mode])
                )

            print(f"ucb-plot K={k}: wrote {len(written)} file(s) ({len(seed_results)} seed(s))")
            for path in written:
                print(f"  {path}")

        for mode in _UCB_MODE_STYLE:
            if not all_k_series[mode]:
                print(f"ucb-plot all-K {mode}: no portfolio-eval-ucb results found; skipping")
                continue
            all_k_path = pickup_dir / f"ucb_pickup_allK_{mode}.pdf"
            all_k_written = _save_ucb_pickup_figures(
                series=all_k_series[mode],
                xscale=xscale,
                out_path=all_k_path,
            )
            print(f"ucb-plot all-K {mode}: wrote {len(all_k_written)} file(s)")
            for path in all_k_written:
                print(f"  {path}")

        for mode in _UCB_REGRET_MODE_STYLE:
            if not all_k_regret_series[mode]:
                print(
                    f"ucb-plot all-K regret {mode}: no portfolio-eval-ucb results found; skipping"
                )
                continue
            all_k_regret_path = regret_dir / f"ucb_regret_allK_{mode}.pdf"
            all_k_regret_written = _save_ucb_pickup_figures(
                series=all_k_regret_series[mode],
                xscale=xscale,
                out_path=all_k_regret_path,
                y_label=_REGRET_Y_LABEL,
                y_limits=None,
            )
            print(f"ucb-plot all-K regret {mode}: wrote {len(all_k_regret_written)} file(s)")
            for path in all_k_regret_written:
                print(f"  {path}")

        for mode in _UCB_RANGE_REGRET_MODE_STYLE:
            if not all_k_range_regret_series[mode]:
                print(
                    f"ucb-plot all-K regret-range {mode}: no portfolio-eval-ucb results "
                    "found; skipping"
                )
                continue
            all_k_range_regret_path = regret_range_dir / f"ucb_regret_range_allK_{mode}.pdf"
            all_k_range_regret_written = _save_ucb_pickup_figures(
                series=all_k_range_regret_series[mode],
                xscale=xscale,
                out_path=all_k_range_regret_path,
                y_label=_RANGE_REGRET_Y_LABEL,
                y_limits=None,
            )
            print(
                f"ucb-plot all-K regret-range {mode}: wrote "
                f"{len(all_k_range_regret_written)} file(s)"
            )
            for path in all_k_range_regret_written:
                print(f"  {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    parser.add_argument("--xscale", choices=["log", "linear"], default="log")
    args = parser.parse_args()

    ucb_plot(args.benchmark, args.xscale)


if __name__ == "__main__":
    main()
