<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Configuring Kokkos

Pepper uses [Kokkos](https://github.com/kokkos/kokkos)
to provide cross-platform support with parallel algorithm implementations.
The [Kokkos Documentation](https://kokkos.github.io/kokkos-core-wiki/index.html)
is a good source for their many CMake build configuration options
to set up Kokkos for the hardware you want to run Pepper on.
You will need to build Kokkos and Pepper separately for each targeted hardware.

During configuration, Pepper will attempt
to find an existing installation of Kokkos.
You can use the CMake variable `Kokkos_ROOT`
during the configuration step of Pepper
to specify the directory where CMake should search
for an existing Kokkos installation.

If Pepper does not find an existing Kokkos installation,
it will automatically download, build, and install it for you,
as an embedded dependency.
On systems without internet access, this automatic download will fail;
see [Configuring Pepper without internet connectivity](offline_installation.md)
for how to handle this.

You can set the CMake variable `CMAKE_DISABLE_FIND_PACKAGE_Kokkos` to `TRUE`,
to force Pepper to use an embedded Kokkos,
even if an external installation is found.
Vice versa, you can set the variable `CMAKE_REQUIRE_FIND_PACKAGE_Kokkos`
to TRUE to require an external Kokkos installation.
In this case, the build will fail if Kokkos is not found.

## Configuring Kokkos for CUDA device support

```{note}
This section assumes the CUDA Toolkit (v11.8 or later) is available.
```

To run Pepper on a CUDA device,
you can use the following snippet:

``` bash
# uncomment only one Kokkos_ARCH:
Kokkos_ARCH=Kokkos_ARCH_VOLTA70
# Kokkos_ARCH=Kokkos_ARCH_AMPERE80
# Kokkos_ARCH=Kokkos_ARCH_HOPPER80

KOKKOS_OPTIONS="-DKokkos_ENABLE_CUDA=On \
                -D$Kokkos_ARCH=On \
                -DKokkos_ENABLE_CUDA_LAMBDA=On \
                -DKokkos_ENABLE_CUDA_CONSTEXPR=On"
```

Then, add `$KOKKOS_OPTIONS` when configuring Kokkos,
if you want to use an external installation of Kokkos.

Alternatively, add `$KOKKOS_OPTIONS` when configuring Pepper,
if you let Pepper download, build, and install its own embedded
version of Kokkos.

```{note}
Above, we specify two options that enable lambda and for `constexpr` support,
which are required to compile Pepper.
If you rely on Pepper to install Kokkos for you,
it is not necessary to specify these two options explicitly,
because Pepper will set these variables anyway.
However, if you use an external installation of Kokkos to compile for CUDA,
these two options need to be set by the user, as in the snippet above.
```

## Experimental options for host SIMD builds

```{warning}
These options are experimental.
They only affect CPU builds (Kokkos Serial and OpenMP backends)
and are not needed for regular use.
```

Pepper stores per-event data in two-dimensional Kokkos views,
indexed by event and by particle (or current).
By default, their memory layout follows the default of the Kokkos
execution space: on GPUs, consecutive events are adjacent in memory
(`Kokkos::LayoutLeft`), on CPUs, the particles of one event are
(`Kokkos::LayoutRight`).

- `PEPPER_HOST_LAYOUT_LEFT` (default `OFF`) uses `Kokkos::LayoutLeft`
  for the event data on CPU backends,
  such that consecutive events are adjacent in memory.
  SIMD vectorization needs this layout for efficient memory access.
  GPU builds are not affected by this option.
  Without `PEPPER_SIMD_ENABLED`,
  avoid batch sizes that are a power of two (e.g. 1024),
  as they cause conflicts in the usage patterns of the L1 cache.
- `PEPPER_SIMD_ENABLED` (default `OFF`) configures Pepper
  for cross-event SIMD vectorization on CPUs.
  This feature is currently under development.
  The option enables `PEPPER_HOST_LAYOUT_LEFT`
  and computes the Berends-Giele recursion for several events at once,
  one per SIMD lane.
  It cannot be combined with the GPU backends of Kokkos.
  SIMD code also needs Kokkos to be configured
  for the target CPU architecture,
  with one of the `Kokkos_ARCH_<CPU>` options,
  e.g. `Kokkos_ARCH_ZEN3` or `Kokkos_ARCH_SKX`.
  Otherwise, each SIMD vector only holds a single event,
  and CMake prints a warning.
  Kokkos has no `Kokkos_ARCH_AVX2` or `Kokkos_ARCH_AVX512` option.
  `Kokkos_ARCH_HSW` and `Kokkos_ARCH_SKX` can serve as generic
  AVX2 and AVX-512 options.
  For the best performance choose `Kokkos_ARCH_NATIVE`,
  but the binary then only runs on CPUs like the build machine.

  ``` bash
  cmake -S . -B build \
          -DCMAKE_BUILD_TYPE=Release \
          -DPEPPER_SIMD_ENABLED=ON \
          -DKokkos_ARCH_NATIVE=ON
  ```

  A `batch_size` of a few hundred events, e.g. 248,
  gives the best throughput in SIMD builds.
  Much smaller batches, such as the default of 8, are considerably slower,
  and larger ones can be slower for processes with many final-state particles
  or when all cores are in use.

## Support for other hardware

See our [Getting started](../tutorials/getting_started-kokkos.md) guide
for other hardware examples.
