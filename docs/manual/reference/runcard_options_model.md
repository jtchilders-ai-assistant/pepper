<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Model options

The `[model]` sections is used to set the parameters of the physics model.
Let's look at a simple example:

```ini
[model]
ew_scheme = G_mu
Z.mass = 91.1876
Z.width = 2.4952
gf = 1.16639e-5
fixed_alpha_s = 0.118
```

Available options are:
- `<particle>.mass`, `<particle>.width`, `<particle>.active`: Set the mass, the
  decay width, or whether a particle is enabled. The particle is named as in a
  process specification, e.g. `Z`, `W`, `A`, `t` or `b` (particle names are
  case-insensitive); masses and widths always apply to the particle and its
  antiparticle alike. Only the neutral electroweak gauge bosons (`Z` and the
  photon `A`) can be disabled, which selects the neutral-current content:
  disabling `A` gives Z-only, disabling `Z` gives photon-only, and keeping
  both enabled gives the coherent `A`/`Z` sum.
  Giving a quark a non-zero mass makes it massive throughout, in the matrix
  element as well as in the phase-space generation, so that for instance
  `b.mass = 4.92` turns `pp -> e+ e- b bbar` into a four-flavour-scheme
  calculation (see `examples/ppzbb`).
  - Default: the masses and widths shown in `examples/defaults.ini`; all
    particles are enabled.
- `fixed_alpha_s`: Set to a positive number, e.g. `0.118`,
  to use a fixed strong coupling with that value.
  If this is not set, a running strong coupling will be determined
  using the LHAPDF6 library.
  - Default: not set
- The description of the other options will be added in the future.
  Please [contact us](../about/contact.md) if you need the information now.
