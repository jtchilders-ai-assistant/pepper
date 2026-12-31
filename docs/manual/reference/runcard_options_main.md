<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2023 Taylor Childers
SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
SPDX-FileCopyrightText: © 2026 Max Knobbe

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Main options

The `[main]` sections is used to select the process
and set some basic behavior.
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
- `n_max_quark_pairs`: Drop every flavor channel of the selected process that
  contains more than this many quark pairs, counting quarks in the initial and
  the final state alike. Useful to keep the cost of high-multiplicity processes
  manageable, at the price of omitting the dropped channels from the cross
  section.
  - Default: no limit
- `batch_size`: The number of events processed simultaneously as a so-called batch.
  This is particularly important for tuning performance on GPU.
  - Default: `8`
- `n_batches`: The minimum number of event batches to be generated in the simulation.
  - Default: `0`
- `n_events`: The minimum number of (non-zero) event batches to be generated in the simulation.
  - Default: `0`
- `rel_stddev`: The maximum relative standard deviation of the total cross section after the simulation.
  - Default: `none` (i.e. there is no error target)
- `independent_events`: Set to `true` to generate statistically independent
  events. By default, all events of a batch share the same process, and groups
  of 32 events share the same helicity configuration, which correlates them. The
  reported Monte-Carlo error does not take this into account and can be much too
  small if there are many processes and few batches. With this option, Pepper
  decides for a large pool of batches at once how many events each process and
  helicity configuration receives, which is equivalent to selecting them for
  each event individually. The events of a pool are shuffled before they are
  written out (except for the `.debug` format). A pool that is interrupted is
  discarded. Enabling this option changes the events generated for a given seed.
  - Default: `false`
- `n_batches_per_pool`: The maximum number of batches in a pool of independent
  events. Each process can add a partly filled batch to a pool, so pools should
  have many more batches than there are processes.
  - Default: `1000`
- `event_pool_memory`: The approximate limit on the host memory used for storing
  the events of a pool until they are written out, in MiB per MPI rank. Pools
  are made smaller if necessary. There is no such limit if no events are
  written out.
  - Default: `1024`
- `max_overweight_xs_contribution`: The maximum fraction of the cross section
  that may come from overweight events, i.e. events whose weight exceeds the
  weight maximum used for unweighting. Larger values give a higher unweighting
  efficiency, at the cost of more events with a weight larger than one.
  - Default: `0.01`
- `verbosity`: The verbosity of Pepper.
  - Default: `info`
  - Options: `error`, `warn`, `info`, `verbose`, `debug`
- `color`: The colorfulness of Pepper's output.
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
- `collision_energy`: The center-of-mass collision energy in GeV units.
  - Default: `13600`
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
    - `H_Tp^2` (the transverse mass of the lepton pair plus the transverse
      momenta of everything else, squared)
    - `H_TMp^2` (same, but with transverse masses for everything else)
    - `hadronic_H_T^2` (the squared sum of the transverse momenta of the
      strongly interacting final-state particles)
    - `inclusive_H_T^2` (the same sum over all final-state particles)
    - `H_TM^2` (the squared sum of the transverse masses of all final-state
      particles)
    - `Sherpa_default_hh` (Sherpa's default core scale for hadron collisions)
    - `Sherpa_ttbar` (Sherpa's `TTBar` core scale for top-pair production)

  Any of these may be followed by a positive divisor, e.g. `mu2 = H_TM^2/4`.

  The `H_T` family reproduces Sherpa's core scales, defined in
  `PHASIC++/Scales/Scale_Setter_Base.C`:

  | Pepper | Sherpa tag | Sherpa function |
  | --- | --- | --- |
  | `H_Tp^2` | `H_Tp2` | `HTprime()` |
  | `H_TMp^2` | `H_TMp2` | `HTMprime()` |
  | `hadronic_H_T^2` | `hH_T2` | `hHT()` |
  | `inclusive_H_T^2` | `H_T2` | `HT()` |
  | `H_TM^2` | `H_TM2` | `HTM()` |

  > A bare `H_T^2` still works and still means `hadronic_H_T^2`, which is what
  > it meant when it was Pepper's only `H_T` scale; a note is printed at
  > startup. Beware that Sherpa's `H_T2` is the *inclusive* sum instead, so the
  > same name denotes different quantities in the two codes.

  `Sherpa_default_hh` reproduces Sherpa's default core scale for hadron
  collisions. Below, "strong" particles are quarks and gluons; all other
  particles are electroweak. The scale depends on the multiplicity and on
  the outgoing particles:
  - For a $2 \to 1$ process, it uses the squared mass of the outgoing
    particle, $\mu^2 = p_1^2$.
  - For a $2 \to 2$ process with two strong outgoing particles, it uses
    $\mu^2 = -\left(1/\hat{s} + 2/(t_1 + t_2) + 2/(u_1 + u_2)\right)^{-1}/\sqrt{2}$,
    with $t_1 = -2\,p_a \cdot p_1$, $t_2 = -2\,p_b \cdot p_2$,
    $u_1 = -2\,p_a \cdot p_2$ and $u_2 = -2\,p_b \cdot p_1$ for the incoming
    momenta $p_{a,b}$ and the outgoing momenta $p_{1,2}$. For massless
    particles, this is $\mu^2 = -\left(1/\hat{s} + 1/\hat{t} + 1/\hat{u}\right)^{-1}/\sqrt{2}$.
  - For a $2 \to 2$ process with two electroweak outgoing particles, it uses
    $\mu^2 = \hat{s}$.
  - For a $2 \to 2$ process with one strong and one electroweak outgoing
    particle, it uses the larger of the squared mass of the electroweak
    particle and the squared transverse momentum of the strong one,
    $\mu^2 = \max(p_\text{EW}^2, p_{T,\text{strong}}^2)$.
  - For higher multiplicities, it uses $\mu^2 = H_T'^2/4$, where $H_T'$ is
    the sum of the transverse masses of the strong particles plus the
    transverse mass of the summed electroweak momenta.

  Sherpa's special treatment of Higgs production is not reproduced, as Pepper
  does not support Higgs production yet.

  `Sherpa_ttbar` reproduces Sherpa's `TTBar` core scale.
  For a $2 \to 2$ process, it uses $\mu^2 = |t - m^2|$ or $|u - m^2|$
  for $gg \to Q\bar{Q}$, picked at random with probabilities proportional
  to the $t$- and $u$-channel contributions to the matrix element,
  $\mu^2 = |t|$ or $|u|$ for $q\bar{q} \to Q\bar{Q}$ with $q \neq Q$,
  depending on how the quark lines connect, and the pure-QCD scale
  of `Sherpa_default_hh` otherwise.
  For all other multiplicities, it uses $\mu^2 = \hat{s}$.
  The result does not depend on the order in which the final-state quark
  and antiquark are given in the process specification.

## Specialized batch size options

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
