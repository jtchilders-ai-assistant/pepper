<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Phase-space optimization and integration

In an initial run, Pepper needs to go through
up to three optimization stages before event generation starts.
Their results are stored in a directory called `pepper_cache`,
such that subsequent runs can skip these stages,
which can be quite time-consuming.

The first stage determines which helicity configurations
give a non-zero contribution. For this, Pepper calculates
the helicity dependent squared matrix elements
for a single momentum configuration.
If a zero is found, the corresponding helicity configuration
is disabled when sampling or summing helicities
to speed up event generation.

The second stage optimises the phase-space sampling,
by means of a trainable phase-space map,
which remaps uniformly distributed random numbers
to a non-uniform target distribution.
The remapping is iteratively adapted to improve
the Monte-Carlo efficiency.

The training is typically in done in several iterations.
In each iteration, a given number of events is generated using the current map.
These events constitute a training sample, which is passed to the optimiser,
which improves the map after each iteration.
The type of training algorithm and the parametrization of the map
is controlled by the `[phase_space].optimiser` setting.
Currently the two possible values are `None`,
which corresponds to the identity map with no training,
and `Vegas`, which corresponds to the
[vegas algorithm](https://vegas.readthedocs.io/en/latest/).
Its parameters can be set
in the [`[phase_space.vegas]`](runcard-options-phase-space-vegas) settings section.

Finally, the third stage optimises the unweighting
by determining a suitably defined weight maximum
needed for the accept-reject algorithm.
This stage is only needed when generating unweighted events,
and is skipped if `unweighting_disabled` is set to `true`
in the `[events]` settings.
The weight maximum is not the true maximum,
which itself is typically numerically unstable,
but a slightly smaller value that allows
a small fraction of events to have weights
that are larger than this reduced weight maximum.
This “overweight” fraction can be configured
with the `max_overweight_xs_contribution`
setting in the `[main]` section of the settings.
To estimate the weight maximum,
events are generated and their weights
are filled into a weight histogram.
This optimization stage is also done
in a customizable number of steps.
The only reason for splitting the calculation into steps
is to present intermediate output to the user of Pepper.

The iterations
for the phase-space, and the unweighting optimization stages,
can be customised by the user.
The number of iterations and the minimum number of events per iteration
can be set by the `n_iter` and the `n_nonzero_min` settings
in the `[phase_space.optimisation]` section of the settings
for the phase-space optimization,
and in the `[phase_space.integration]` section
for the unweighting optimization.
A third setting, `n_nonzero_min_growth_factor`,
can be used to iteratively increase
the minimum number of events per iteration,
with the first iteration starting with `n_nonzero_min` events.

For the phase-space optimization stage,
a convergence-based stopping criterion can be enabled
by setting `convergence_threshold`
in the `[phase_space.optimisation]` section to a positive value.
The optimization then stops as soon as
the relative Monte-Carlo error of the integrand
(normalized per phase-space point,
such that the criterion is independent
of the number of events per iteration)
has not improved by more than the given relative threshold
for `n_converged_iter` consecutive iterations (default: 3),
and every partonic subprocess has been sampled with nonzero points.
With the criterion enabled, `n_iter` acts as
the maximum number of iterations instead of a fixed count.
A reasonable starting point is
`convergence_threshold = 0.05`,
i.e. the optimization stops after the error estimate fails
three times in a row to improve by at least 5 %.
The criterion is disabled by default.

```{admonition} Default optimization parameters
The default values are chosen to give meaningful
results in typical use cases.
However, there is no guarantee that the optimization stages
are well converged. 
It is possible that significantly better event generation efficiencies
can be achieved by changing the parameters.
In particular it can be useful to increase `n_nonzero_min`.
```
