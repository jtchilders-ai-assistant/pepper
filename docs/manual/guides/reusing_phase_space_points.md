<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

(guides-reusing-phase-space-points)=
# Re-using phase-space points from an event file

Instead of generating phase-space points,
Pepper can take them from an event file
that a previous run has written in the
[LHEH5 format](../reference/lheh5_format.md).
This is useful whenever the same points
should be evaluated more than once,
for example to re-weight a sample with different scales or PDFs,
or to compare two versions of Pepper on identical kinematics.

To enable this, set the `integrator` option
(or, equivalently, `points_file`)
in the `[phase_space]` section
to the path of the event file:

```ini
[phase_space]
integrator = events.hdf5
```

Pepper recognizes the path by its `.hdf5` extension,
so file names without that extension are not accepted.

```{note}
Pepper must be configured with HDF5 support to enable this feature.
```

## What is read, and what is recalculated

For each event, Pepper takes the four-momenta of all external particles
from the `particles` data set,
and the phase-space weight from the `EXTRA__PSWeight` column
of the `events` data set.
Since other generators can define that column differently,
only files written by Pepper are accepted,
as identified by the `generatorName` attribute of the `init` data set.
Files that predate that attribute are assumed to stem from Pepper.
The longitudinal momentum fractions $x_1$ and $x_2$
are reconstructed from the energies of the incoming particles.

Everything else is recalculated as in an ordinary run:
the cuts are applied, the scales are set,
the squared matrix element is evaluated,
and the PDFs are convoluted.
This is what makes the feature useful —
the settings of the second run do not have to agree
with those of the run that produced the file.

Since there is nothing left to sample,
the phase-space optimization stage is skipped,
and so is the unweighting optimization stage
(see [](phasespace_optimization.md)).
The points are consumed in the order in which they appear in the file,
and the run stops with an error
if the file does not hold enough of them.

Chili can not always resolve the kinematics of a point.
Such a point is identified and given a zero weight
before the cuts are applied,
so that it does not contribute to the cross section.
Points like these are part of the file
when it was written with `zero_weight_output_disabled = false`,
and the same filter is therefore applied here,
whenever the `phasespaceGenerator` attribute of the input file
(see [](../reference/lheh5_format.md))
identifies Chili as the generator of its points.
Files written before the LHEH5 format version 2.5.0
do not carry that attribute, and are filtered as if they did:
for points from any other generator, the filter changes nothing.

```{note}
This feature is not the same as reading events
via the `input_path` setting in the `[events]` section,
which injects *random numbers* that are then mapped
to momenta by the phase-space generator as usual
(see [](reading_events.md)).
Here, the momenta themselves are read,
and no phase-space mapping takes place at all.
```

(guides-reusing-phase-space-points-reproducing)=
## Reproducing the original run

A common use case is to reproduce a run exactly,
i.e. to obtain the same event weights as the run
that wrote the phase-space points.
Pepper draws the same random-number sequence as the original run,
by reporting that run's phase-space dimensionality,
which is recorded as `numRandomNumbers` in the `procInfo` data set
of the input file. The random numbers reserved for the phase space
are then drawn as usual and simply discarded,
so that all subsequent draws — for the flavor-process selection,
the helicity sampling, the leading-color selection and the unweighting —
land at the same positions of the sequence as they did originally.

On top of that, three conditions have to be met.
Pepper emits a warning when any of them is violated.

**The process cache of the original run has to be present.**
The cache under `pepper_cache/{process}`
(see [](reusing_cached_results.md))
holds the selection weights for the flavor processes
and for the helicity configurations
that the original run arrived at during its warmup.
These do not depend on the phase-space generator,
so they are read back in even though
the phase-space optimization stage is skipped.
Without them, Pepper falls back to unoptimized selection weights,
picks different helicity configurations than the original run,
and therefore assigns different weights to the very same momenta.

**The file has to record `numRandomNumbers`.**
Pepper always writes this field since LHEH5 format version 2.4.0.
Older files only carry it when they were written with random numbers output
enabled, i.e. with `random_numbers = true` in the `[events]` section.
Without it, the length of the per-event random-number sequence
of the original run is unknown and can not be replayed.

**Every phase-space point of the original run has to be in the file.**
By default, Pepper writes out only events with a non-zero weight,
and unweighting discards events as well.
In both cases the stored points no longer line up
with the trials of the original run,
so its random-number sequence can not be followed
beyond the first discarded point.
The run that writes the file therefore has to use:

```ini
[events]
zero_weight_output_disabled = false
unweighting_disabled = true
```

Pepper detects the mismatch by comparing the number of stored events
with the number of trials they account for,
and warns if points have been discarded.
The remaining points are still re-evaluated in that case —
only the correspondence to the original run is lost.

```{note}
The run reading the points also has to treat helicities the same way as
the original run, i.e. sample them if that run sampled them. This is
required for identical event weights anyway, and it additionally lets
Pepper tell apart the phase-space random numbers from the one used for
the helicity selection, which `numRandomNumbers` counts as well.
```

```{admonition} Floating-point round-off
:class: note
Even when all conditions are met,
the event weights agree only up to floating-point round-off
(relative deviations of order $10^{-12}$).
The reason is that Pepper shuffles the z direction
of the momenta to symmetrize the initial state
*after* the matrix element has been evaluated,
but *before* the event is written out.
Re-evaluating the matrix element on the momenta as stored in the file
therefore follows a slightly different arithmetic path
than the original evaluation.
```

## Limitations

The current implementation reads all points into memory
when the file is opened,
and it assumes that the file contains a single partonic channel,
i.e. multiple flavor processes are not supported.
