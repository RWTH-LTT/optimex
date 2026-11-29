---
title: Documentation
icon: lucide/house
tags:
  - introduction
  - getting started
---

# Time-Explicit Life Cycle Optimization

`optimex` finds the technology choices that minimize an environmental impact or cost: *which* processes to install and *how much* to operate them, for a single year or along a transition pathway. It accounts for *when* life cycle flows occur and *how* technologies and supply chains change over time, and it builds on [Brightway](https://brightway.dev).

[:lucide-rocket: Get Started](content/quickstart.md){ .md-button .md-button--primary } [:lucide-play: Try in Browser](https://mybinder.org/v2/gh/RWTH-LTT/optimex/main?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbasic_example.ipynb){ .md-button } [:lucide-file-text: Read the Paper](https://doi.org/10.1021/acs.est.6c06868){ .md-button } [:fontawesome-brands-github: GitHub](https://github.com/RWTH-LTT/optimex){ .md-button }

---

## Why LCA Users Need This

LCA tells you the impact of a product system you have defined. Decision questions are different: *which* technologies to choose and at what scale. Life Cycle Optimization (LCO) answers them by making technology choice and capacity decision variables.

But LCA and LCO are usually static. All flows are collapsed to one point in time, the background system is fixed, and the years between construction, operation, and end-of-life are ignored. This matters even for a single decision: a plant built today runs on future electricity and is dismantled in a future economy. Along a transition, it matters more: the same technology installed in 2025 or in 2035 has very different life cycle impacts.

`optimex` makes both the assessment and the optimization time-explicit.

---

## What Time-Explicit Means

<div class="grid cards" markdown>

-   :lucide-hourglass:{ style="color: #4dabf7; margin-right: 0.25rem;" } **When Flows Occur**

    ---

    Construction, operation, and end-of-life are spread over their actual years instead of collapsed to one point.

-   :lucide-settings:{ style="color: #69db7c; margin-right: 0.25rem;" } **How Technologies Evolve**

    ---

    Foreground performance is fixed by the installation year (vintage), and background inputs come from time-specific databases, e.g., from [premise](https://premise.readthedocs.io).

-   :lucide-arrow-up-down:{ style="color: #ffa94d; margin-right: 0.25rem;" } **How Plants Operate**

    ---

    Installation and operation are separate decisions, so cleaner vintages can be dispatched first.

-   :lucide-trending-up:{ style="color: #da77f2; margin-right: 0.25rem;" } **How Impacts Accumulate**

    ---

    Dynamic characterization, such as radiative forcing or dynamic GWP, can serve as the objective or as a climate budget.

</div>

Together, these reveal what static models cannot: whether a pathway keeps annual and cumulative budgets, and strategies such as early clean overcapacity that idles fossil assets, or technology diversification around transient resource bottlenecks. [Why Time Matters](content/theory_why_time_matters.md) explains the reasoning, [How It Works](content/theory_how_it_works.md) the formulation, and [Scope and Limits](content/theory_scope_and_limits.md) what is not modeled.

---

## Beyond a Single Optimum

A study rarely ends with one optimal solution. `optimex` supports the questions that follow:

:lucide-badge-euro:{ style="color: #ffa94d;" } **What does it cost?**
:   Minimize discounted costs with impact limits as constraints, and trace the trade-off between cost and impact. [Minimizing Costs](content/minimizing_costs.md), [Trade-offs](content/trade_offs.md)

:lucide-list-ordered:{ style="color: #4dabf7;" } **What if assumptions change?**
:   Solve sweeps over limits, prices, or scenarios together and compare them in one table. [Sweeps and Scenarios](content/series.md)

:lucide-dices:{ style="color: #e599f7;" } **How robust is the result?**
:   Propagate the uncertainty of LCA data and prices by Monte Carlo: how often is a technology optimal, and how likely is a budget kept? [Uncertainty](content/uncertainty.md)

The time-explicit inventories are computed once, so these variants are fast to solve.

---

## Built on Brightway

You model the foreground as in a standard LCA and add temporal information to the exchanges: when they occur, whether they scale with installation or operation, and how they change with vintage. `optimex` does the rest.

- **Reuse your models:** optimize product systems you already built for LCA
- **No lock-in:** any Brightway-compatible database, e.g., ecoinvent, premise, or your own
- **Open stack:** Pyomo or linopy with open-source or commercial LP solvers

!!! tip "Already made a time-explicit LCA with bw_timex?"

    Temporalized models from [`bw_timex`](https://docs.brightway.dev/projects/bw-timex/en/latest/) can be used in `optimex` directly.

---

## Where Timing Matters

- **Decarbonizing supply chains:** electricity, hydrogen, or steel inputs that change over the system's lifetime
- **Emerging technologies:** strong learning between vintages, e.g., electrolyzers or direct air capture
- **Circular economy:** long material residence times that delay secondary supply
- **Carbon removal and biogenic carbon:** temporary storage and uptake with distinct temporal profiles
- **Multi-regional sourcing:** regions with different decarbonization trajectories

---

## Where to Start

<div class="grid cards" markdown>

-   :lucide-play:{ style="color: #4dabf7; margin-right: 0.25rem;" } **New to optimex**

    ---

    Run the [Basic Example](content/examples/basic_example.md): a complete study with dummy processes, no ecoinvent needed. Then skim the [Workflow Overview](content/workflow.md).

-   :lucide-database:{ style="color: #69db7c; margin-right: 0.25rem;" } **Have a Brightway model**

    ---

    Add time-specific [Background Data](content/background_data.md) and temporal information to your [Foreground](content/foreground_modeling.md).

-   :lucide-flask-conical:{ style="color: #ffa94d; margin-right: 0.25rem;" } **Want a realistic study**

    ---

    The [Methanol & Pig Iron Case Study](content/examples/methanol_and_iron.md) uses ecoinvent and premise, with water and iridium limits. Costs and uncertainty have [examples](content/examples/index.md) of their own.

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
