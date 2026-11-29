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

**Time-explicit Life Cycle Optimization for Brightway.**

`optimex` finds the technology choices that minimize an environmental impact or cost: *which* processes to install and *how much* to operate them, for a single year or along a transition pathway. It accounts for *when* life cycle flows occur and *how* technologies and supply chains change over time.

[Documentation](https://optimex.readthedocs.io/) · [Try in your browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb) · [Paper](https://doi.org/10.1021/acs.est.6c06868)

## Why LCA users need this

LCA tells you the impact of a product system you have defined. Decision questions are different: *which* technologies to choose and at what scale. Life Cycle Optimization (LCO) answers them by making technology choice and capacity decision variables.

But LCA and LCO are usually static. All flows are collapsed to one point in time, the background system is fixed, and the years between construction, operation, and end-of-life are ignored. This matters even for a single decision: a plant built today runs on future electricity and is dismantled in a future economy. Along a transition, it matters more: the same technology installed in 2025 or in 2035 has very different life cycle impacts.

`optimex` makes both the assessment and the optimization time-explicit.

## What time-explicit means

- **When flows occur.** Construction, operation, and end-of-life are spread over their actual years instead of collapsed to one point.
- **How technologies and supply chains evolve.** Foreground performance is fixed by the installation year (vintage), and background inputs come from time-specific databases, e.g., generated with [premise](https://premise.readthedocs.io). Electricity used in 2040 is assessed with the 2040 grid.
- **How plants are operated.** Installation and operation are separate decisions, so cleaner vintages can be dispatched first.
- **How impacts accumulate.** Dynamic characterization, such as radiative forcing or dynamic GWP, can serve as the objective or as a climate budget.

Together, these reveal what static models cannot: whether a pathway keeps annual and cumulative budgets, and strategies such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. The [paper](https://doi.org/10.1021/acs.est.6c06868) shows this in a methanol and pig iron case study.

## Beyond a single optimum

A study rarely ends with one optimal solution. `optimex` supports the questions that follow:

- **What does it cost?** Minimize discounted costs with impact limits as constraints, and trace the trade-off between cost and impact.
- **What if assumptions change?** Solve sweeps over limits, prices, or scenarios together and compare them in one table.
- **How robust is the result?** Propagate the uncertainty of LCA data and prices by Monte Carlo: how often is a technology optimal, and how likely is a budget kept?

The time-explicit inventories are computed once, so these variants are fast to solve.

## Built on Brightway

You model the foreground as in a standard LCA and add temporal information to the exchanges: when they occur, whether they scale with installation or operation, and how they change with vintage. `optimex` does the rest.

- **Reuse your models:** optimize product systems you already built for LCA, or temporalized models from [`bw_timex`](https://github.com/brightway-lca/bw_timex)
- **No lock-in:** any Brightway-compatible database, e.g., ecoinvent, premise, or your own
- **Open stack:** [Pyomo](https://www.pyomo.org) or [linopy](https://linopy.readthedocs.io) with open-source or commercial LP solvers

## Where timing matters

- **Decarbonizing supply chains:** electricity, hydrogen, or steel inputs that change over the system's lifetime
- **Emerging technologies:** strong learning between vintages, e.g., electrolyzers or direct air capture
- **Circular economy:** long material residence times that delay secondary supply
- **Carbon removal and biogenic carbon:** temporary storage and uptake with distinct temporal profiles
- **Multi-regional sourcing:** regions with different decarbonization trajectories

## Get started

Run the [Basic Example](https://optimex.readthedocs.io/en/latest/content/examples/basic_example/) [in your browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb), or install `optimex` with an open-source solver:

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

The [Quick Start](https://optimex.readthedocs.io/en/latest/content/quickstart/) fills in the `...`.

## Documentation

**[optimex.readthedocs.io](https://optimex.readthedocs.io/)**

| Section | Contents |
|---|---|
| [Installation](https://optimex.readthedocs.io/en/latest/content/installation/) | pip, conda, uv, solvers, Apple Silicon |
| [User Guide](https://optimex.readthedocs.io/en/latest/content/workflow/) | Background data, foreground modeling, costs, constraints, analyses, results |
| [Examples](https://optimex.readthedocs.io/en/latest/content/examples/) | Basic, cost, uncertainty, and the methanol and pig iron case study |
| [Theory](https://optimex.readthedocs.io/en/latest/content/theory_why_time_matters/) | Why time matters, the formulation, and [scope and limits](https://optimex.readthedocs.io/en/latest/content/theory_scope_and_limits/) |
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
