<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Batched matrix elements

Host applications that need many tree-level matrix elements,
such as fixed-order calculations evaluating real(-real) corrections,
can let Pepper evaluate them for many phase-space points at once
using `Pepper::Process::me2_batch`.
The points are processed in batches of Pepper's event batch size,
so that the evaluation can make use of hardware acceleration,
for example on GPUs.

## Usage

```cpp
Pepper::Initialization_settings init_settings {argc, argv};
init_settings.set_me2_only(true);   // required: no PDF and flux factors
init_settings.set_batch_size(4096); // the API default is 1
init_settings.disable_cuts();       // if the host applies its own cuts
Pepper::initialize(init_settings);

Pepper::Process proc {"g g -> g g g"};

// momenta[(point * n_ptcl + leg) * 4 + mu], with (E, px, py, pz)
std::vector<double> momenta {/* ... */};
std::vector<double> me2(n_points);
proc.me2_batch(n_points, momenta.data(), me2.data());
```

The momenta follow the same conventions as for the single-point `me2`:
the first two are the (physical) incoming momenta,
and the legs are ordered as in the process specification.
The results are summed over colors and helicities,
include averaging and symmetry factors,
and use the couplings as configured for Pepper.
The cuts are applied as configured,
and points that fail them get a zero result.
Host applications that apply their own cuts,
or need matrix elements close to unresolved limits
(for example for the subtraction terms of a fixed-order calculation),
can disable all of Pepper's cuts at once using
`Pepper::Initialization_settings::disable_cuts()`.
Since the default phase-space generator requires a minimum jet transverse momentum,
this also selects the Rambo generator,
which Pepper uses internally, e.g. to find the non-vanishing helicity configurations
when a process is constructed.
As for the other initialization settings,
cut values and the phase-space generator set in a runcard still take precedence.
Each MPI rank evaluates its own points independently.

The process must consist of a single flavor channel,
and helicities must be summed, which is the API default.

The single-point `me2` (with or without fixed external currents)
is the same evaluation for a single point,
with the same conventions and requirements.
It is hence fine to use it e.g. for testing,
but `me2_batch` should be preferred when many points are to be evaluated.

## Fixed helicities

The helicities of some or all legs can be fixed,
where both the fixed legs and their helicities may differ from point to point:

```cpp
// helicities[point * n_ptcl + leg]
std::string helicities {/* e.g. "+*-*+" for a point of a 2->3 process */};
proc.me2_batch(n_points, momenta.data(), helicities.data(), me2.data());
```

For each leg, `'+'` or `'-'` fixes its helicity,
and `'*'` sums over it.
The fixed helicities are the physical ones, also for the incoming legs.
Pepper constructs the external states of the fixed legs itself,
so the results do not depend on any phase or gauge conventions
of the host application.
The result is summed over the helicities of all other legs,
with the averaging factors of the unpolarized case.
Hence, summing over both helicities of each fixed leg
reproduces the unpolarized result.
Since fewer helicity configurations need to be summed,
fixing helicities makes the evaluation cheaper.

## Fixed external currents

The external states of one or two legs can be replaced
by currents provided by the host application,
which may differ from point to point:

```cpp
// currents[(point * n_fixed + f) * 4 + mu], where f indexes the fixed legs
std::vector<std::complex<double>> currents {/* ... */};
proc.me2_batch(n_points, momenta.data(), {2, 4}, currents.data(), me2.data());
```

The result is then summed over the helicities of all other legs,
with the averaging factors of the unpolarized case.
Hence, summing over a complete set of polarization vectors for each fixed leg
reproduces the unpolarized result.
Contracting with arbitrary complex vectors
gives access to spin-correlated matrix elements,
for example in collinear limits.
When only helicities need to be fixed,
fixed helicities should be preferred,
since currents must follow Pepper's phase and gauge conventions
to be combined consistently with the external states of the other legs.

Fixed helicities and fixed currents can not be combined with cached
or parity-symmetric helicity summing (`main.helicity_summing_options`),
since these rely on symmetries that fixed helicities and currents break.

A complete example can be found in
`examples/using-cpp-bindings/main_me2_batch.cpp`.
