---
title: Documentation
icon: lucide/house
tags:
  - introduction
  - getting started
---

# Time-Explicit Life Cycle Optimization

`optimex` optimizes technology choices for minimal environmental impact or cost: *which* processes to install and *how much* to operate them, in a single year or along a transition pathway. Unlike static Life Cycle Optimization (LCO), it resolves *when* life cycle exchanges occur and *how* foreground and background systems change over time. It builds on [Brightway](https://brightway.dev).

[:lucide-rocket: Get Started](content/quickstart.md){ .md-button .md-button--primary } [:lucide-play: Try in Browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb){ .md-button } [:lucide-file-text: Read the Paper](https://doi.org/10.1021/acs.est.6c06868){ .md-button } [:fontawesome-brands-github: GitHub](https://github.com/RWTH-LTT/optimex){ .md-button }

---

## Why LCA Users Need This

LCA quantifies the impacts of a defined product system. Decisions require choosing between systems: which technologies, at what capacity. LCO makes these choices decision variables.

Conventional LCA and LCO are static: all exchanges are aggregated at one point in time and linked to one background database. Yet a plant built today runs on future electricity and is decommissioned in a future economy. Along a transition, the same technology installed in 2025 or in 2035 has different life cycle impacts. `optimex` makes both the inventory and the optimization time-explicit.

---

## What Time-Explicit Means

<div class="grid cards" markdown>

-   :lucide-hourglass:{ style="color: #4dabf7; margin-right: 0.25rem;" } **Temporal Distribution**

    ---

    Construction, operation, and end-of-life exchanges occur in their actual years instead of at one point in time.

-   :lucide-settings:{ style="color: #69db7c; margin-right: 0.25rem;" } **Prospective Systems**

    ---

    Foreground performance depends on the installation year (vintage). Background exchanges link to prospective databases for the year they occur, e.g., from [premise](https://premise.readthedocs.io).

-   :lucide-arrow-up-down:{ style="color: #ffa94d; margin-right: 0.25rem;" } **Capacity and Operation**

    ---

    Installation and operation are separate decision variables, so cleaner vintages are dispatched first and capacity can idle.

-   :lucide-trending-up:{ style="color: #da77f2; margin-right: 0.25rem;" } **Dynamic LCIA**

    ---

    Emissions are characterized when they occur, e.g., with radiative forcing or dynamic GWP, as objective or climate budget.

</div>

This reveals strategies static models miss, such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. See [Why Time Matters](content/theory_why_time_matters.md) and the [paper](https://doi.org/10.1021/acs.est.6c06868).

---

## What You Can Do

<div class="grid cards" markdown>

-   :lucide-leaf:{ style="color: #69db7c; margin-right: 0.25rem;" } **Minimize Impacts**

    ---

    Minimize any LCIA category under annual or cumulative limits on impacts, resources, and deployment.

    [:lucide-arrow-right: Impacts](content/minimizing_impacts.md) · [Constraints](content/constraints.md)

-   :lucide-badge-euro:{ style="color: #ffa94d; margin-right: 0.25rem;" } **Minimize Costs**

    ---

    Minimize discounted costs under impact limits, and trace the Pareto front between cost and impact.

    [:lucide-arrow-right: Costs](content/minimizing_costs.md) · [Trade-offs](content/trade_offs.md)

-   :lucide-list-ordered:{ style="color: #4dabf7; margin-right: 0.25rem;" } **Sweeps and Scenarios**

    ---

    Solve variants of limits, prices, or scenario assumptions in one call and compare them in one table.

    [:lucide-arrow-right: Sweeps and Scenarios](content/series.md)

-   :lucide-dices:{ style="color: #da77f2; margin-right: 0.25rem;" } **Uncertainty**

    ---

    Propagate inventory and price uncertainty by Monte Carlo: how often is a technology optimal, how likely is a limit met?

    [:lucide-arrow-right: Uncertainty](content/uncertainty.md)

</div>

Inventories are computed once; variants only re-solve the optimization.

---

## Where Timing Matters

- **Decarbonizing supply chains:** electricity, hydrogen, or steel inputs change over the system's lifetime
- **Emerging technologies:** performance improves strongly between vintages, e.g., electrolyzers or direct air capture
- **Circular economy:** long material residence times delay secondary supply
- **Carbon removal and biogenic carbon:** the timing of uptake and release determines the climate effect
- **Multi-regional sourcing:** regions decarbonize at different rates

---

## Built on Brightway

Model the foreground as in a standard LCA and add temporal information to its exchanges.

- **Reuse your models:** existing Brightway product systems, and temporalized models from [`bw_timex`](https://docs.brightway.dev/projects/bw-timex/en/latest/)
- **Any database:** ecoinvent, premise, or your own
- **Open stack:** Pyomo or linopy, with open-source or commercial LP solvers

---

## Where to Start

<div class="grid cards" markdown>

-   :lucide-play:{ style="color: #4dabf7; margin-right: 0.25rem;" } **New to optimex**

    ---

    Run the [Basic Example](content/examples/basic_example.md): a complete study without ecoinvent. Then read the [Workflow](content/workflow.md).

-   :lucide-database:{ style="color: #69db7c; margin-right: 0.25rem;" } **Have a Brightway model**

    ---

    Add [Background Data](content/background_data.md) and temporal information to your [Foreground](content/foreground_modeling.md).

-   :lucide-flask-conical:{ style="color: #ffa94d; margin-right: 0.25rem;" } **Want a realistic study**

    ---

    The [Methanol & Pig Iron Case Study](content/examples/methanol_and_iron.md) uses ecoinvent and premise, with water and iridium limits.

-   :lucide-code:{ style="color: #da77f2; margin-right: 0.25rem;" } **Looking something up**

    ---

    The [Quick Start](content/quickstart.md) is a condensed reference; the [API Reference](api/index.md) documents every function.

</div>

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
