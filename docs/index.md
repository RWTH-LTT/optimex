---
title: Documentation
icon: lucide/house
tags:
  - introduction
  - getting started
---

# Time-Explicit Life Cycle Optimization

`optimex` finds the technology transition pathway that minimizes an environmental impact or cost: *which* processes to install, *when*, and *how much* to operate them. Unlike static Life Cycle Optimization (LCO), it keeps track of when each life cycle exchange occurs, which background system supplies it, and how technologies improve over time. It builds on [Brightway](https://brightway.dev), so existing LCA models can be reused.

[:lucide-rocket: Get Started](content/quickstart.md){ .md-button .md-button--primary } [:lucide-play: Try in Browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb){ .md-button } [:lucide-file-text: Read the Paper](https://doi.org/10.1021/acs.est.6c06868){ .md-button } [:fontawesome-brands-github: GitHub](https://github.com/RWTH-LTT/optimex){ .md-button }

---

## What Time-Explicit Adds

| | Static LCO | `optimex` |
|---|---|---|
| **Life cycle stages** | All exchanges at one point in time | Construction, operation, and end-of-life spread over their actual years |
| **Background system** | One database | Background inputs come from the database of the year they occur (interpolated) |
| **Foreground technologies** | Fixed performance | Vintage-specific performance, locked in at installation |
| **Operation** | Capacity always runs at full load | Installation and operation are separate decisions; cleaner vintages are dispatched first |
| **Impact assessment** | Static characterization | Static or dynamic (radiative forcing, dynamic GWP) |
| **Limits** | Totals only | Annual and cumulative limits on impacts, resources, and deployment |

This reveals strategies that static models miss, such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. [Why Time Matters](content/theory_why_time_matters.md) explains the reasoning, [How It Works](content/theory_how_it_works.md) the formulation, and [Scope and Limits](content/theory_scope_and_limits.md) what is not modeled.

---

## Where to Start

<div class="grid cards" markdown>

-   :lucide-play:{ style="color: #4dabf7; margin-right: 0.25rem;" } **New to optimex**

    ---

    Run the [Basic Example](content/examples/basic_example.md): a complete study with dummy processes, no ecoinvent needed. Then skim the [Workflow Overview](content/workflow.md).

-   :lucide-database:{ style="color: #69db7c; margin-right: 0.25rem;" } **Have a Brightway model**

    ---

    Add time-specific [Background Data](content/background_data.md) and temporal information to your [Foreground](content/foreground_modeling.md). Models from [`bw_timex`](https://docs.brightway.dev/projects/bw-timex/en/latest/) can be reused directly.

-   :lucide-flask-conical:{ style="color: #ffa94d; margin-right: 0.25rem;" } **Want a realistic study**

    ---

    The [Methanol & Pig Iron Case Study](content/examples/methanol_and_iron.md) uses ecoinvent and premise, with water and iridium limits.

-   :lucide-code:{ style="color: #da77f2; margin-right: 0.25rem;" } **Looking something up**

    ---

    The [Quick Start](content/quickstart.md) is a condensed reference; the [API Reference](api/index.md) documents every function.

</div>

---

## Features

- **Objectives:** minimize any LCIA category ([Impacts](content/minimizing_impacts.md)) or discounted cost under impact limits ([Costs](content/minimizing_costs.md))
- **Constraints:** cumulative and annual impact budgets, resource limits, deployment and capacity limits, existing capacity ([Constraints](content/constraints.md))
- **Analyses:** [sweeps and scenarios](content/series.md), Pareto fronts between cost and impact ([Trade-offs](content/trade_offs.md)), Monte Carlo [uncertainty](content/uncertainty.md)
- **Results:** installation, operation, production, impacts, and costs per process and year as DataFrames and plots ([Results](content/postprocessing.md))
- **Solving:** Pyomo or linopy backend; HiGHS, GLPK, Gurobi, and other LP solvers ([Solving](content/solving.md))

---

## Citation

If you use `optimex`, please cite:

> Diepers, T., Tautorus, J., Hartmann, J. M., & von der Assen, N. (2026). A Framework for Time-Explicit Life Cycle Optimization. *Environmental Science & Technology*. [https://doi.org/10.1021/acs.est.6c06868](https://doi.org/10.1021/acs.est.6c06868)

??? quote "BibTeX"

    ```bibtex
    @article{diepers2026optimex,
      title   = {A Framework for Time-Explicit Life Cycle Optimization},
      author  = {Diepers, Timo and Tautorus, Jan and Hartmann, Jan Marcus and von der Assen, Niklas},
      journal = {Environmental Science \& Technology},
      year    = {2026},
      doi     = {10.1021/acs.est.6c06868}
    }
    ```

## Contact

Questions: [Timo Diepers](mailto:timo.diepers@ltt.rwth-aachen.de) and [Jan Tautorus](mailto:jan.tautorus@rwth-aachen.de). Bugs and ideas: [open an issue](https://github.com/RWTH-LTT/optimex/issues). `optimex` is open source under the [BSD 3-Clause License](content/license.md).
