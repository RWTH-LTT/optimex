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

`optimex` optimizes technology choices for minimal environmental impact or cost: *which* processes to install and *how much* to operate them, in a single year or along a transition pathway. Unlike static Life Cycle Optimization (LCO), it resolves *when* life cycle exchanges occur and *how* foreground and background systems change over time.

[Documentation](https://optimex.readthedocs.io/) · [Try in your browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb) · [Paper](https://doi.org/10.1021/acs.est.6c06868)

## Why LCA users need this

LCA quantifies the impacts of a defined product system. Decisions require choosing between systems: which technologies, at what capacity. LCO makes these choices decision variables.

Conventional LCA and LCO are static: all exchanges are aggregated at one point in time and linked to one background database. Yet a plant built today runs on future electricity and is decommissioned in a future economy. Along a transition, the same technology installed in 2025 or in 2035 has different life cycle impacts. `optimex` makes both the inventory and the optimization time-explicit.

## What time-explicit means

- **Temporal distribution:** construction, operation, and end-of-life exchanges occur in their actual years instead of at one point in time.
- **Prospective systems:** foreground performance depends on the installation year (vintage). Background exchanges link to prospective databases for the year they occur, e.g., from [premise](https://premise.readthedocs.io).
- **Capacity and operation:** installation and operation are separate decision variables, so cleaner vintages are dispatched first and capacity can idle.
- **Dynamic LCIA:** emissions are characterized when they occur, e.g., with radiative forcing or dynamic GWP, as objective or climate budget.

This reveals strategies static models miss, such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. See the [paper](https://doi.org/10.1021/acs.est.6c06868) for a methanol and pig iron case study.

## What you can do

- **Minimize impacts:** any LCIA category, under annual or cumulative limits on impacts, resources, and deployment.
- **Minimize costs:** discounted costs under impact limits, and the Pareto front between cost and impact.
- **Sweeps and scenarios:** solve variants of limits, prices, or scenario assumptions in one call and compare them in one table.
- **Uncertainty:** propagate inventory and price uncertainty by Monte Carlo: how often is a technology optimal, how likely is a limit met?

Inventories are computed once; variants only re-solve the optimization.

## Where timing matters

- **Decarbonizing supply chains:** electricity, hydrogen, or steel inputs change over the system's lifetime
- **Emerging technologies:** performance improves strongly between vintages, e.g., electrolyzers or direct air capture
- **Circular economy:** long material residence times delay secondary supply
- **Carbon removal and biogenic carbon:** the timing of uptake and release determines the climate effect
- **Multi-regional sourcing:** regions decarbonize at different rates

## Built on Brightway

Model the foreground as in a standard LCA and add temporal information to its exchanges.

- **Reuse your models:** existing Brightway product systems, and temporalized models from [`bw_timex`](https://github.com/brightway-lca/bw_timex)
- **Any database:** ecoinvent, premise, or your own
- **Open stack:** [Pyomo](https://www.pyomo.org) or [linopy](https://linopy.readthedocs.io), with open-source or commercial LP solvers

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
