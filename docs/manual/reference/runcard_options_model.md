<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Main options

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
- `fixed_alpha_s`: Set to a positive number, e.g. `0.118`,
  to use a fixed strong coupling with that value.
  If this is not set, a running strong coupling will be determined
  using the LHAPDF6 library.
  - Default: not set
- The description of the other options will be added in the future.
  Please [contact us](../about/contact.md) if you need the information now.
