<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2023 Taylor Childers

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Main options

The `[main]` sections is used to select the process
and set some basic behaviour.
Let's look at a simple example:

```ini
[main]
process = d db -> u ub
batch_size = 100
n_batches = 10
verbosity = debug
random_seed = 1234
```

Available options are:
- `process`: This can one of `ppjj`, `ppee` or `pptt`. Appending the character
  `j` $n$ times will add $n$ additional final-state jets to the process.
  Alternatively, a partonic channel can be specified by giving a
  whitespace-separated list of particles using `->` to separate initial- and
  final-state particles. An example would be `d db -> u ub`. More than one
  channel can be specified by giving them as a comma-separated list,
  e.g. `d db -> u ub, d db -> c cb, ...`
  - Default: There is no default. This option must be set explicitly,
    either in the runcard or by using the `-p|--process` command line argument.
- `batch_size`: The number of events processed simultaneously as a so-called batch.
  This is particularly important for tuning performance on GPU.
  - Default: `1`
- `n_batches`: The minimum number of event batches to be generated in the simulation.
  - Default: `0`
- `n_events`: The minimum number of (non-zero) event batches to be generated in the simulation.
  - Default: `0`
- `rel_stddev`: The maximum relative standard deviation of the total cross section after the simulation.
  - Default: `none` (i.e. there is no error target)
- `verbosity`: The verbosity of Pepper.
  - Default: `info`
  - Options: `error`, `warn`, `info`, `verbose`, `debug`
- `color`: The colourfulness of Pepper's output.
  - Default: `automatic`
  - Options: `automatic`, `always`, `never`
- `device_id`: The device ID when running on machines equipped with multiple devices (usually: GPU).
  - Default: `-1` (which lets the system select the device)
  - Options: any non-negative integer to select a specific device, or `a:b:c`,
    where `a`, `b` and `c` are integers, and the device ID is evaluated with the following equation:
    $a + (rank\_id * c) % b$.
- `seed`: The random seed used in the simulation.
  (Or rather, the offset from the internally used default random seed.)
  - Default: `0`
- `collision_energy`: The centre-of-mass collision energy in GeV units.
  - Default: `14000`
- `helicity_summing`: Set to `true` to use helicity summing instead of sampling
  - Default: `false`
- `helicity_integrator`: Set to `false` to disable improved helicity sampling.
   This Option is ignored when helicities are summed.
  - Default: `true`
- `helicity_summing_options`:
   Flags that steer the use of symmetries to accelerate helicity summing.
   Adding the flag `c` enables caching results of the recursion's final reduction step,
   while adding `p` enables the use of parity symmetry (if possible).
  - Default: `cp`
  - Options: `c`, `p`, `cp`
- `mu2`: The squared scale, setting both the factorization and renormalization scales.
  - Default: `m_Z^2`
  - Options:
    - `m_Z^2` (squared Z mass)
    - `m_W^2` (squared W mass)
    - `m_t^2` (squared top-quark mass)
    - `H_Tp^2` (the squared sum of the transverse Z or W mass
      and the transverse jet momenta)
    - `H_Tp^2/2` (same, but devided by two)
    - `H_T^2/2` (the squared sum of the transverse jet momenta, divided by two)
    - `H_TM^2/2` (the squared sum of the transverse jet masses, divided by two)
- `fixed_alpha_s`: Set to a positive number, e.g. `0.118`,
  to use a fixed strong coupling with that value.
  If this is not set, a running strong coupling will be determined using the LHAPDF6 library.
  - Default: not set

## Specialised batch size options

The two subsections `[main.gpu]` and `[main.cpu]`
can be used to set the batch size depending on the device type used, like so:

```ini
[main.cpu]
batch_size = 100

[main.gpu]
batch_size = 1024
```

These batch size settings take precedence over the batch size within `[main]`,
if the given device is used.
Thus, the same runcard can be used for different architectures.
