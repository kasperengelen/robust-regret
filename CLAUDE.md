# robust-regret

## Agent skills

### Issue tracker

Issues are GitHub Issues on kasperengelen/robust-regret, used through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Setup

Use UV to manage the environment:

```bash
uv sync        # install dependencies
uv run python  # run scripts
```

## Linting & type checking

```bash
uv run ruff check .              # lint (config in pyproject.toml [tool.ruff])
uv run mypy robust_regret  # type check (config in pyproject.toml [tool.mypy])
```

`mypy` is scoped to the `robust_regret` package (where the
full-type-annotation rule below applies) and excludes not-yet-implemented
milestone skeletons by name (see `[tool.mypy] exclude` in `pyproject.toml`);
remove a file from that list once its milestone implements it. `tests/`
and `scripts/` are linted by ruff but not held to `disallow_untyped_defs`.

## Markov models

Markov models are represented using [Stormvogel](https://github.com/stormchecker/stormvogel).

See `examples/stormvogel_mdp_api_example.py` for basic API usage: building an MDP with the Bird API (`bird.BirdState`, `bird.build_bird`), and iterating over states, actions, and successor distributions.

See `examples/stormvogel_pmdp_api_example.py` for the parametric variant: declaring parameters with `parametric.symbol`, building a pMDP with symbolic transition probabilities, and instantiating it into a concrete model with `model.get_instantiated_model`.

## Working on issues

1. **Plan** — before touching any code, present a plan to the user. Do not proceed until it is approved.
2. **Branch** — create a dedicated branch for the issue (no permission needed).
3. **Implement** — make all changes and commit everything to the branch.
4. **Pull request** — open a PR, then stop. Do not merge.
