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
from pathlib import Path

import graphviz
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from stormvogel.model.action import EmptyAction
from stormvogel.model.model import Model
from stormvogel.parametric.region import RectangularRegion, plot_regions

from robust_regret.array_mdp import ParametricArrayMDP, Policy, realized_reward
from robust_regret.domain import midpoint

MAX_STATES_TO_RENDER = 200


def render_model(
    model: Model,
    path: Path,
    valuation: dict[str, float] | None = None,
    policy: Policy | None = None,
) -> Path:
    if len(model.states) > MAX_STATES_TO_RENDER:
        raise ValueError(
            f"Refusing to render a model with {len(model.states)} states "
            f"(> {MAX_STATES_TO_RENDER}); inspect via model.summary() instead."
        )
    if valuation is not None:
        model = model.get_instantiated_model(valuation)

    dot_text = model.to_dot()
    dot_text = _relabel_states(model, dot_text)
    dot_text = _normalize_dot_identifiers(model, dot_text)
    dot_text = _quote_dot_identifiers(dot_text)
    dot_text = _annotate_rewards(model, dot_text)
    if policy is not None:
        dot_text = _highlight_policy(model, dot_text, policy)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dot_path = path.with_suffix(".dot")
    dot_path.write_text(dot_text)

    try:
        graphviz.Source(dot_text).render(outfile=str(path), cleanup=True)
    except Exception as exc:
        raise RuntimeError(
            f"Wrote DOT source to {dot_path}, but could not render {path}: "
            "the Graphviz 'dot' binary does not appear to be installed."
        ) from exc
    return path


def render_benchmark(
    model: ParametricArrayMDP,
    domain: RectangularRegion,
    out_dir: Path,
    valuation: dict[str, float] | None = None,
    parametric: bool = False,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if parametric and domain.bounds:
        resolved_valuation = None
    else:
        resolved_valuation = valuation if valuation is not None else midpoint(domain)

    model_path = out_dir / "model.png"
    try:
        written = render_model(model.model, model_path, valuation=resolved_valuation)
    except ValueError as exc:
        print(f"render_benchmark: {exc}")
        return []
    except RuntimeError as exc:
        print(f"render_benchmark: {exc}")
        return [model_path.with_suffix(".dot")]
    return [written]


def _relabel_states(model: Model, dot_text: str) -> str:
    for index, state in enumerate(model.states):
        joined_labels = ", ".join(state.labels)
        display = joined_labels if joined_labels else str(index)
        dot_text = dot_text.replace(f"{state.state_id}: {joined_labels}", display)
    return dot_text


def _normalize_dot_identifiers(model: Model, dot_text: str) -> str:
    for state in model.states:
        dot_text = dot_text.replace(str(state), str(state.state_id))
    return dot_text


def _quote_dot_identifiers(dot_text: str) -> str:
    lines = []
    for line in dot_text.splitlines():
        if " [ " not in line:
            lines.append(line)
            continue
        ids_part, sep, rest = line.partition(" [ ")
        if " -> " in ids_part:
            source, target = ids_part.split(" -> ", 1)
            ids_part = f'"{source}" -> "{target}"'
        else:
            ids_part = f'"{ids_part}"'
        lines.append(ids_part + sep + rest)
    return "\n".join(lines)


def _annotate_rewards(model: Model, dot_text: str) -> str:
    reward_model = model.rewards[0] if model.rewards else None
    if reward_model is None:
        return dot_text

    for state, transition in model.transitions.items():
        for action, branch in transition:
            from_node = (
                str(state.state_id)
                if action == EmptyAction
                else f"{state.state_id}{action.label}"
            )
            for prob, succ in branch:
                reward = realized_reward(reward_model, state, action, succ)
                if reward == 0:
                    continue
                target = str(succ.state_id)
                old = f'"{from_node}" -> "{target}" [ label = "{prob}" ];'
                new = f'"{from_node}" -> "{target}" [ label = "{prob} | r={reward:g}" ];'
                dot_text = dot_text.replace(old, new)
    return dot_text


def _highlight_policy(model: Model, dot_text: str, policy: Policy) -> str:
    states = list(model.states)
    for state_index, action_index in enumerate(policy):
        state = states[state_index]
        actions = [action for action, _ in model.transitions[state]]
        if action_index >= len(actions):
            continue
        action = actions[action_index]
        node = str(state.state_id)
        old = f'"{node}" -> "{node}{action.label}" [ label = "{action.label}" ];'
        new = (
            f'"{node}" -> "{node}{action.label}" '
            f'[ label = "{action.label}", color = "red", penwidth = 2 ];'
        )
        dot_text = dot_text.replace(old, new)
    return dot_text


def render_cells(
    domain: RectangularRegion,
    cells: list[RectangularRegion],
    path: Path,
    points: list[dict[str, float]] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    param_names = list(domain.bounds.keys())

    if len(param_names) == 1:
        ax = _plot_cells_1d(param_names[0], cells, points)
    else:
        x_param, y_param = param_names[0], param_names[1]
        regions = [(cell, "unknown") for cell in cells]
        ax = plot_regions(regions, param_order=(x_param, y_param))
        if points:
            xs = [pt[x_param] for pt in points]
            ys = [pt[y_param] for pt in points]
            ax.scatter(xs, ys, c="black", marker="x", zorder=5, label="samples")
            ax.legend()

    fig = ax.figure
    assert isinstance(fig, Figure)
    fig.savefig(path)
    plt.close(fig)
    return path


def render_samples(
    domain: RectangularRegion,
    points: list[dict[str, float]],
    path: Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    param_names = list(domain.bounds.keys())

    if len(param_names) == 1:
        ax = _plot_samples_1d(param_names[0], domain, points)
    else:
        ax = _plot_samples_2d(param_names[0], param_names[1], domain, points)

    fig = ax.figure
    assert isinstance(fig, Figure)
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_samples_1d(
    param_name: str, domain: RectangularRegion, points: list[dict[str, float]]
) -> plt.Axes:
    _, ax = plt.subplots(figsize=(6, 1.5))
    xs = [pt[param_name] for pt in points]
    ax.scatter(xs, [0] * len(xs), c="black", marker="x", zorder=5, label="samples")
    ax.set_xlim(domain.bounds[param_name])
    ax.set_xlabel(param_name)
    ax.set_yticks([])
    ax.legend()
    return ax


def _plot_samples_2d(
    x_param: str, y_param: str, domain: RectangularRegion, points: list[dict[str, float]]
) -> plt.Axes:
    _, ax = plt.subplots()
    xs = [pt[x_param] for pt in points]
    ys = [pt[y_param] for pt in points]
    ax.scatter(xs, ys, c="black", marker="x", zorder=5, label="samples")
    ax.set_xlim(domain.bounds[x_param])
    ax.set_ylim(domain.bounds[y_param])
    ax.set_xlabel(x_param)
    ax.set_ylabel(y_param)
    ax.legend()
    return ax


def _plot_cells_1d(
    param_name: str, cells: list[RectangularRegion], points: list[dict[str, float]] | None
) -> plt.Axes:
    _, ax = plt.subplots(figsize=(6, 1.5))
    for cell in cells:
        lo, hi = cell.bounds[param_name]
        ax.axvspan(lo, hi, alpha=0.2, edgecolor="black")
    if points:
        xs = [pt[param_name] for pt in points]
        ax.scatter(xs, [0] * len(xs), c="black", marker="x", zorder=5, label="samples")
        ax.legend()
    ax.set_xlabel(param_name)
    ax.set_yticks([])
    return ax
