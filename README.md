<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/optimex_dark_nomargins.svg" height="50">
    <img alt="optimex logo" src="docs/_static/optimex_light_nomargins.svg" height="50">
  </picture>
</h1>

[![paper](https://img.shields.io/badge/ES%26T-10.1021%2Facs.est.6c06868-blue)](https://doi.org/10.1021/acs.est.6c06868)
[![Read the Docs](https://img.shields.io/readthedocs/optimex?label=documentation)](https://optimex.readthedocs.io/)
[![PyPI - Version](https://img.shields.io/pypi/v/optimex?color=%2300549f)](https://pypi.org/project/optimex/)
[![Conda Version](https://img.shields.io/conda/v/diepers/optimex?label=conda)](https://anaconda.org/diepers/optimex)
[![tests](https://img.shields.io/github/actions/workflow/status/RWTH-LTT/optimex/python-test.yml?label=tests)](https://github.com/RWTH-LTT/optimex/actions/workflows/python-test.yml)
[![codecov](https://codecov.io/gh/RWTH-LTT/optimex/graph/badge.svg)](https://codecov.io/gh/RWTH-LTT/optimex)
[![License](https://img.shields.io/conda/l/diepers/optimex)](https://github.com/RWTH-LTT/optimex/blob/main/LICENSE)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb)

**Time-explicit Life Cycle Optimization (LCO) for Brightway.**

`optimex` finds the technology choices that minimize an environmental impact or cost: *which* processes to install and *how much* to operate them, for a single year or along a transition pathway. Unlike static LCO, it keeps track of when each life cycle exchange occurs, which background system supplies it, and how technologies improve over time.

## Why LCA users need this

LCA tells you the impact of a product system you have defined. Decision questions are different: *which* technologies to choose and at what scale, for one point in time or along a transition. Life Cycle Optimization answers them by making technology choice and capacity decision variables.

But LCA and LCO are usually static. All flows are collapsed to a single point in time, the background system is fixed, and the years between construction, operation, and end-of-life are ignored. This matters even for a single decision: a plant built today runs on future electricity and is dismantled in a future economy. Along a transition, it matters more: the same technology installed in 2025 or in 2035 has very different life cycle impacts. `optimex` makes both the assessment and the optimization time-explicit.

## What time-explicit adds

| | Static LCO | `optimex` |
|---|---|---|
| **Life cycle stages** | All exchanges at one point in time | Construction, operation, and end-of-life spread over their actual years |
| **Background system** | One database | Background inputs come from the database of the year they occur (interpolated) |
| **Foreground technologies** | Fixed performance | Vintage-specific performance, locked in at installation |
| **Operation** | Capacity always runs at full load | Installation and operation are separate decisions; cleaner vintages are dispatched first |
| **Impact assessment** | Static characterization | Static or dynamic (radiative forcing, dynamic GWP) |
| **Limits** | Totals only | Annual and cumulative limits on impacts, resources, and deployment |

This reveals strategies that static models miss, such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. See the [paper](https://doi.org/10.1021/acs.est.6c06868) for the method and a methanol and pig iron case study.

## Built on Brightway

You model the foreground as in a standard LCA, with products, processes, and exchanges, and add temporal information as exchange attributes: when an exchange occurs, whether it scales with installation or operation, and how it changes with vintage. `optimex` does the rest.

- **Reuse your models:** temporalize and optimize product systems you already built for LCA, or reuse temporalized models from [`bw_timex`](https://github.com/brightway-lca/bw_timex) directly
- **No lock-in:** any Brightway-compatible database, e.g., ecoinvent, premise, or your own
- **Familiar workflow:** if you know Brightway, you know how to build an `optimex` foreground

## Features

- **Objectives:** minimize any LCIA category, or discounted cost under impact limits
- **Constraints:** cumulative and annual impact budgets, resource limits, deployment and capacity limits, existing (brownfield) capacity
- **Analyses:** parameter sweeps and scenarios, Pareto fronts between cost and impact, Monte Carlo uncertainty propagation
- **Scales:** Pyomo or [linopy](https://linopy.readthedocs.io) backend; HiGHS, GLPK, Gurobi, and other LP solvers

## Quick start

Try it without installing: [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb)

Or install with an open-source solver:

```bash
pip install "optimex[highs]"
```

With foreground and time-specific background databases in a Brightway project, a study looks like this:

```python
from optimex import lca_processor, converter, optimizer, postprocessing

config = lca_processor.LCAConfig(demand=..., temporal=..., characterization_methods=...)
lca_data = lca_processor.LCADataProcessor(config)    # time-explicit inventories

manager = converter.ModelInputManager()
inputs = manager.parse_from_lca_processor(lca_data)
inputs = manager.override(cumulative_category_impact_limits={"water_use": 1e9})

model = optimizer.create_model(inputs, name="study", objective_category="climate_change")
solved, objective, results = optimizer.solve_model(model, solver_name="highs")

postprocessing.PostProcessor(solved).plot_installation()
```

The [Quick Start](https://optimex.readthedocs.io/en/latest/content/quickstart/) fills in the `...`; the [Basic Example](https://optimex.readthedocs.io/en/latest/content/examples/basic_example/) runs from scratch, without ecoinvent.

## Documentation

**[optimex.readthedocs.io](https://optimex.readthedocs.io/)**

| Section | Contents |
|---|---|
| [Installation](https://optimex.readthedocs.io/en/latest/content/installation/) | pip, conda, uv, solvers, Apple Silicon |
| [User Guide](https://optimex.readthedocs.io/en/latest/content/workflow/) | Background data, foreground modeling, constraints, results |
| [Examples](https://optimex.readthedocs.io/en/latest/content/examples/) | Basic, cost, uncertainty, and the methanol and pig iron case study |
| [Theory](https://optimex.readthedocs.io/en/latest/content/theory_how_it_works/) | Formulation, and [scope and limits](https://optimex.readthedocs.io/en/latest/content/theory_scope_and_limits/) |
| [API Reference](https://optimex.readthedocs.io/en/latest/api/) | All modules |

For time-explicit LCA *without* optimization, use [`bw_timex`](https://docs.brightway.dev/projects/bw-timex/en/latest/).

## Citation

If you use `optimex`, please cite:

> Diepers, T., Tautorus, J., Hartmann, J. M., & von der Assen, N. (2026). A Framework for Time-Explicit Life Cycle Optimization. *Environmental Science & Technology*. https://doi.org/10.1021/acs.est.6c06868

<details>
<summary>BibTeX</summary>

```bibtex
@article{diepers2026optimex,
  title   = {A Framework for Time-Explicit Life Cycle Optimization},
  author  = {Diepers, Timo and Tautorus, Jan and Hartmann, Jan Marcus and von der Assen, Niklas},
  journal = {Environmental Science \& Technology},
  year    = {2026},
  doi     = {10.1021/acs.est.6c06868}
}
```

</details>

## Contact and contributing

Questions: [Timo Diepers](mailto:timo.diepers@ltt.rwth-aachen.de) and [Jan Tautorus](mailto:jan.tautorus@rwth-aachen.de). Bugs and ideas: [open an issue](https://github.com/RWTH-LTT/optimex/issues). Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

Developed at the [Institute of Technical Thermodynamics, RWTH Aachen University](https://www.ltt.rwth-aachen.de). Released under the [BSD 3-Clause License](LICENSE).
