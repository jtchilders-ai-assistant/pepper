<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Phase-space options

The `[phase_space]` section selects how phase-space points are generated
and how the corresponding mapping is optimised.
Let's look at a simple example:

```ini
[phase_space]
integrator = basic chili
optimiser = Vegas
enhance_function = Max(Ht2,Vpt2)
```

Available options are:
- `integrator` (alias: `points_file`): The phase-space generator.
  Instead of a generator name, a path to an LHEH5 event file
  ending in `.hdf5` can be given, in which case the momenta and phase-space
  weights are read from that file instead of being generated, see
  [](../guides/reusing_phase_space_points.md).
  - Default: `basic chili`
  - Options: `basic chili` (aliases: `chili`, `chili(basic)`), `rambo`,
    or a path to an `.hdf5` file
- `optimizer` (alias: `optimiser`): The training algorithm and parametrization
  used to optimise the phase-space mapping, see
  [](../guides/phasespace_optimisation.md).
  - Default: `Vegas`
  - Options: `Vegas`, `None` (the identity map, i.e. no training)
- `enhance_function`: A function used to enhance the phase space in certain
  regions, at the expense of a non-uniform event weight distribution.
  - Default: `None`
  - Options:
    - `None`
    - `Vpt2` (aliases: `Zpt2`, `Wpt2`)
    - `Max(Ht2,Vpt2)` (aliases: `Max(Ht2,Zpt2)`, `Max(Ht2,Wpt2)`,
      `Max_Ht2_Vpt2`, ...)
    - `Log(Max(Ht,Vpt))` (aliases: `Log(Max(Ht,Zpt))`, `Log(Max(Ht,Wpt))`,
      `Log_Max_Ht_Vpt`, ...)
    - `Max(Ht2,ttpt2)` (alias: `Max_Ht2_ttpt2`)
- `use_cached_results`: Set to `false` to ignore existing cached
  optimization/integration results, see [](../guides/reusing_cached_results.md).
  - Default: `true`
- `write_cached_results`: Set to `false` to disable writing optimization/
  integration results to the cache.
  - Default: `true`
- `cache_path`: The directory holding the per-process cache subdirectories.
  - Default: `pepper_cache`
- `integration_info_output_enabled`: Set to `true` to print the cross section
  of each integration step to stdout.
  - Default: `false`

```{note}
Improved helicity sampling is steered by the `helicity_integrator` option,
which lives in the `[main]` section, see [](runcard_options_main.md).
```

(runcard-options-phase-space-vegas)=
## Vegas options

The settings subsection `[phase_space.vegas]` contains the parameters
for the [vegas algorithm](https://vegas.readthedocs.io/en/latest/).
They are only used if `optimiser = Vegas` (the default).

Available options are:
- `alpha`: Damping parameter for the vegas importance sampling.
  A small `alpha` corresponds to slow but stable convergence,
  while a large `alpha` speeds up convergence,
  but may have an adverse effect on the numerical stability
  of the optimization.
  - Default: `0.8`
- `n_bins`: The number of bins per phase-space dimension.
  - Default: `100`

(runcard-options-phase-space-warmup)=
## Optimization and integration options

The two settings subsections `[phase_space.optimisation]`
(alias: `[phase_space.optimization]`) and `[phase_space.integration]`
steer the iterations of the phase-space optimization stage
and of the unweighting optimization stage, respectively.
Both stages are described in [](../guides/phasespace_optimisation.md).

Available options in both subsections are:
- `n_iter`: The number of iterations. If a convergence-based stopping
  criterion is enabled (see `convergence_threshold`), this acts as the
  maximum number of iterations instead.
  - Default: `15` for `[phase_space.optimisation]`,
    `3` for `[phase_space.integration]`
- `n_nonzero_min`: The minimum number of non-zero events per iteration.
  - Default: `10000` for `[phase_space.optimisation]`,
    `50000` for `[phase_space.integration]`
- `n_nonzero_min_growth_factor`: Factor by which `n_nonzero_min` is
  multiplied after each iteration.
  - Default: `1` (i.e. the same number of events in every iteration)

The following options are only used in `[phase_space.optimisation]`:
- `convergence_threshold`: Set to a positive value (e.g. `0.05`) to enable a
  convergence-based stopping criterion: the optimization then stops as soon as
  the relative integrand error has not improved by more than this threshold
  for `n_converged_iter` consecutive iterations, and every subprocess has been
  sampled with non-zero points.
  - Default: `0` (i.e. the criterion is disabled)
- `n_converged_iter`: The number of consecutive iterations without significant
  improvement after which the optimization counts as converged.
  - Default: `3`
