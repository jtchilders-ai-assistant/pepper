<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2023 Max Knobbe
SPDX-FileCopyrightText: © 2023 Stefan Höche
SPDX-FileCopyrightText: © 2023 Taylor Childers

SPDX-License-Identifier: GPL-3.0-or-later
-->

<img src="docs/manual/logo.png" alt="Pepper Logo" />

# Pepper

Pepper
(**P**ortable **E**ngine for the **P**roduction of **P**arton-level **E**vent **R**ecords)
is an efficient parton-level event generator to simulate high-energy physics
at colliders such as the Large Hadron Collider (LHC).
It is scalable from a laptop to large High Performance Computing (HPC) clusters.

This README covers basic installation instructions,
as well as information about Pepper's copyright and third-party components.
For more detailed information,
please consult the [Pepper manual](https://spice-mc.gitlab.io/pepper/).

If you have a question that is not covered in the manual,
you can [contact us](https://spice-mc.gitlab.io/pepper/about/contact.html).

If you want to contribute, that's wonderful!
Please have a look at our [contributor's guide](CONTRIBUTING.md).

# Installation

Pepper is mainly written in C++ and uses the Kokkos portability
framework. We have
validated that Pepper compiles and runs
on x86 and ARM64 CPU (single- or multi-threaded),
as well as Nvidia, Intel, and AMD GPU accelerator hardware,
see [arXiv:2311.06198](https://arxiv.org/abs/2311.06198).
For a full list of hardware supported by Kokkos,
see [the Kokkos README](https://github.com/kokkos/kokkos).
Parallel execution using MPI (Message Passing Interface)
is also fully supported.

Configuring the project requires `CMake` v3.19.0 or later,
`git`, and a compiler supporting C++17.

There is no package manager support yet
(but if needed, we can provide Spack recipes).
Hence, Pepper must be compiled from source.

You can download a compressed copy of the source code from the
[Pepper releases page](https://gitlab.com/spice-mc/pepper/-/releases),
and then unpack the downloaded file.
You can do both steps in a single terminal command:
```
curl -L https://gitlab.com/spice-mc/pepper/-/archive/x.y.z/pepper-x.y.z.tar.gz | tar -xzf -
```
Here, `x.y.z` must be replaced with the version to download,
e.g., `1.10.0`.
You can then change into the unpacked source code directory:
`cd pepper-x.y.z`.

Alternatively, you check out the latest commit using:
```
git clone https://gitlab.com/spice-mc/pepper.git`
```
Add the option `--branch x.y.z` to check out
a specific release `x.y.z`.
You can then change into the cloned source code directory:
`cd pepper`.

Being inside the source code directory,
you first need to configure the build system:
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```
You can then build Pepper:
```
cmake --build build --parallel 3
```
Optionally, you can now run our tests to validate your build:
```
ctest --test-dir build --parallel 3
```
Finally, you can install Pepper:
```
cmake --build build --target install -DCMAKE_INSTALL_PREFIX=/path/to/install
```
Here, replace `/path/to/install` with the desired installation directory.
You are now ready to do a test run of Pepper:
```
mkdir test-run
cd test-run
/path/to/install/pepper --process "d db -> e+ e-" --collision-energy 91.2 --n-events 1000 --output-disabled
```
This will first run some optimization steps
(which is only necessary when running a setup for the first time).
Then, it will generate 1000 `d db -> e+ e-` parton-level events
with a center-of-mass energy of 91.2 GeV, close to the Z-boson pole.
The generated events are discarded (via `--output-disabled`),
but the total cross section of the process will be displayed.

# Required dependency: Kokkos

[Kokkos](https://kokkos.org/about/overview/)
is the only non-optional dependency.
However, if Pepper does not find an already installed version of Kokkos,
it will automatically download and build its own copy of the library.

# Optional dependencies

During configuration,
Pepper tries to find the following external packages:

- `HepMC3`
- `HDF5`
- `MPI`
- `Chili` (as an external package; the internal basic implementation of the Chili phase space integrator is always available)
- `LHAPDF`
- `pybind11`

Use the following option to manually specify
the location of a package,
e.g. if it is not in a standard location:
```
cmake -D<PACKAGE>_ROOT=/path/to/package/prefix
```
Packages that install `pkg-config` package definition files such as `LHAPDF`
will additionally be found when the `PKG_CONFIG_PATH` environment variable
includes the directory containing the `<package_name>.pc` file.

You can prevent Pepper from trying to find these packages and link against them:
```
cmake -D<PACKAGE>_DISABLED=TRUE
```

For both `<PACKAGE>_ROOT` and `<PACKAGE>_DISABLED` options,
`<PACKAGE>` is one of the above listed packages,
and must be given case-sensitively,
i.e. `HepMC3_ROOT` is correct,
while `HEPMC3_ROOT` is incorrect and will have no effect.

# Detailed compilation instructions

Detailed compilation instructions can be found in the manual:

* [Getting started](docs/manual/tutorials/getting_started-kokkos.md)
  [HTML version](https://spice-mc.gitlab.io/pepper/tutorials/getting_started-kokkos.html)

Until and including version 1.5.0, Pepper was released in two variants:
The main Kokkos-based variant, and the now discontinued "native" variant,
which used the native CUDA API and thus only allowed to use
hardware acceleration with Nvidia GPUs.
The installation instructions are still available in the manual:

* [Getting started (old native variant)](docs/manual/tutorials/getting_started-native.md)
  [HTML version](https://spice-mc.gitlab.io/pepper/tutorials/getting_started-native.html)

# Copyright

Copyright (C) 2023–2025 The Pepper Collaboration

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see [GNU licenses](https://www.gnu.org/licenses/).

# Third party components

The following components included in Pepper (or downloaded during configuration
via CMake) are licensed under free or open source licenses. We wish to thank
the contributors to those projects.

- [HighFive - HDF5 header-only C++ Library](https://bluebrain.github.io/HighFive/)
- [argparse](https://github.com/p-ranav/argparse)
- [mINI](https://github.com/pulzed/mINI)
- [RapidFuzz](https://github.com/rapidfuzz/rapidfuzz-cpp)
- [zstr - A C++ ZLib wrapper](https://github.com/mateidavid/zstr)
- [Bitmask](https://github.com/oliora/bitmask)
- [Boost Histogram](https://www.boost.org/doc/libs/1_83_0/libs/histogram/doc/html/index.html)
- [tree.hh - STL-like templated tree class](https://github.com/kpeeters/tree.hh/)
- [doctest.h - the lightest feature-rich C++ single-header testing framework for unit tests and TDD](https://github.com/doctest)
- [cereal - A C++11 library for serialization](https://github.com/USCiLab/cereal)
- The `ContiguousStream` class of the
  [Empirical library of tools for developing useful, efficient, reliable, and available scientific software](https://github.com/devosoft/Empirical)
