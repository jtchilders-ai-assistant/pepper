<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>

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

## Support for other hardware

See our [Getting started](../tutorials/getting_started-kokkos.md) guide
for other hardware examples.
