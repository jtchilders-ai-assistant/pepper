<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2024 Taylor Childers
SPDX-FileCopyrightText: © 2025 Carla Lopez

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Getting started

These instructions cover installing Pepper and its dependencies.
While Kokkos is a required dependency,
other dependencies such as LHAPDF are optional.

The installation requires CMake v3.22 or later,
and a recent compiler.
We currently support Kokkos 4.x and 5.0,
and try to match their respective
[minimum compiler requirements](https://kokkos.org/kokkos-core-wiki/get-started/requirements.html).
Also see our [list of systems we test regularly in the CI](../reference/ci_tested_systems.md).

There is an example [Build Script](https://gitlab.com/spice-mc/pepper/-/blob/main/scripts/build_pepper.sh?ref_type=heads) with configurable parameters on the top that will go through the process of building Kokkos, dependencies, and Pepper. You can run it using `bash build_pepper.sh <install-path>`.

## Select hardware support

Pepper uses [Kokkos](https://github.com/kokkos/kokkos)
to provide cross-platform support with parallel algorithm implementations.

Below, we will assume that you let Pepper
install an embedded version of Kokkos automatically,
which is the most convenient option.
To select the hardware you want to run Pepper on,
we will therefore pass the appropriate Kokkos flags
to Pepper below.
Pepper's configuration passes them on without modification
to the configuration of the embedded version of Kokkos.

If you want to use an external installation of Kokkos,
then the Kokkos flags must be passed directly to Kokkos
during its configuration, before configuring Pepper.

For more details,
see [Configuring Kokkos](../guides/kokkos.md).

### No special hardware support

We do not need any special Kokkos configuration options
if we want to run Pepper serially on the CPU.

```bash
KOKKOS_OPTIONS=""
```

### CUDA devices

If you want to run Pepper on a CUDA device,
set the following variables in your terminal.

``` bash
# uncomment only one Kokkos_ARCH:
Kokkos_ARCH=Kokkos_ARCH_VOLTA70
# Kokkos_ARCH=Kokkos_ARCH_AMPERE80
# Kokkos_ARCH=Kokkos_ARCH_HOPPER80

KOKKOS_OPTIONS="-DKokkos_ENABLE_CUDA=On \
                -D$Kokkos_ARCH=On"
```

We use `Kokkos_ENABLE_CUDA`
and specify the CUDA device to compile for with `Kokkos_ARCH`.
In this case it was `VOLTA70` for the Nvidia V100 GPU,
but we can swap that out for other CUDA architectures.
All the options are listed on the
[Kokkos CMake Keywords](https://kokkos.github.io/kokkos-core-wiki/keywords.html)
page.

### Installing Pepper and Kokkos for CPUs with OpenMP threading

Set the following variables to use OpenMP built into GCC
to run parallel portions of the code across multiple CPU cores.

``` bash
KOKKOS_OPTIONS="-DKokkos_ENABLE_OPENMP=On -DKokkos_ARCH_SKX=On"
```

In this example, we will be running on an Intel Skylake,
so our Kokkos architecture option is set to `Kokkos_ARCH_SKX`.
See
[Kokkos CPU architectures](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html#cpu-architectures)
for a list of CPU architectures supported by Kokkos.
This should usually only be required to achieve the best optimisation.
Therefore, if you do not find your CPU hardware on the list,
you can safely remove the Kokkos architecture option from `KOKKOS_OPTIONS`.

### Installing Kokkos on AMD GPUs with HIP/ROCm

This installation uses HIP/ROCm to run parallel portions of the code
on AMD GPUs.
We set the Kokkos architecture option to `Kokkos_ARCH_AMD_GFX90A`
for AMD MI250 usage.

``` bash
KOKKOS_OPTIONS="-DKokkos_ENABLE_HIP=On \
                -DKokkos_ARCH_AMD_GFX90A=On \
                -DCMAKE_CXX_COMPILER=$(which hpcc)"
```

## Third party libraries

In the following we describe how optional external libraries are used by Pepper,
and provide compilation instructions for most of them.
Your mileage with these instructions might vary;
in doubt please refer to the manual of the respective package.

### Message Passing Interface (MPI)

Pepper uses MPI to utilize many CPU cores in parallel.
Excellent scaling has been shown for up to 1000 cores
on the Polaris system
at the Argonne Leadership Computing Facility {cite}`Bothmann:2023gew`.

An MPI installation is usually best provided by the local system admins
to ensure best performance.

### HDF5

Pepper uses the HDF5 database library to write partonic events to persistent storage,
see [](../guides/writing_events.md).

To achieve best performance when using MPI,
writing all events generated across all MPI nodes into a single output file,
HDF5 needs to have been configured with `--enable-parallel`.

The following snippet provides an example of installing HDF5 yourself,
assuming that MPI is available
(if not,
remove the `--enable-parallel` and `--enable-parallel-tools` arguments):
```bash
git clone -b hdf5-1_14_2 https://github.com/HDFGroup/hdf5.git 
cd hdf5

HDF5_ROOT="$HOME/.opt/hdf5-1.14.2"

autoreconf -i
./configure --prefix="$HDF5_ROOT" --enable-parallel --enable-parallel-tools
make -j install

# exporting this variable allows Pepper's configuration to find HDF5
export HDF5_ROOT
```

### LHAPDF

Pepper uses the LHAPDF library to evaluate parton density functions (PDF).

For best performance when running on GPU,
you should install the
[`kokkos_version` branch](https://gitlab.com/hepcedar/lhapdf/-/tree/kokkos_version)
of LHAPDF.
This allows Pepper to evaluate PDF directly on the GPU.

To achieve best performance when using MPI,
LHAPDF needs to be configured with `--enable-mpi`.
Then LHAPDF will load PDF sets only once for all ranks,
not on each rank individually.

While the python interface of LHAPDF is very useful in general,
it is not used by Pepper.
Hence, you can configure LHAPDF with `--disable-python`.
This removes the dependencies on `python` and `cython`,
which can simplify the installation experience.
At this point, the only dependencies should be
`git` (for cloning the branch, see the example below),
`autoconf`,
`automake`,
`libtool`,
and optionally a package that provides MPI bindings,
such as `openmpi-devel`.

The following snippet provides an example of installing LHAPDF yourself,
assuming that MPI support is desired
(if not, remove the `--enable-mpi` argument from the `./configure` line):
```bash
# Clone the kokkos_version branch of LHAPDF
git clone -b kokkos_version https://gitlab.com/hepcedar/lhapdf.git
cd lhapdf

# Specify installation path (modify as needed)
LHAPDF_ROOT="$HOME/.opt/lhapdf-kokkos_version"

# Install LHAPDF
autoreconf -i
./configure --prefix="$LHAPDF_ROOT" --enable-mpi --disable-python
make -j install

# Ensure that the installed `lhapdf-config` can be found
PATH="$LHAPDF_ROOT/bin:$PATH"

# Export this variable to allow Pepper's configuration to find LHAPDF
export PKG_CONFIG_PATH="$(lhapdf-config --libdir)/pkgconfig:$PKG_CONFIG_PATH"

# Install the PDF sets used by your setups;
# here we install only the default `NNPDF30_nlo_as_0118` set used by Pepper.
curl -L "http://lhapdfsets.web.cern.ch/lhapdfsets/current/NNPDF30_nlo_as_0118.tar.gz" \
                     | tar xz -C $(lhapdf-config --datadir)
```
This should suffice to have a working installation of LHAPDF for Pepper.
However, if you want to interact with this LHAPDF installation
using the installed `lhapdf` binary,
you might need to additionally set up some run-time search paths.
For more details,
see [the LHAPDF manual](https://www.lhapdf.org/install#install_paths).

### FORM

For standard processes and jet multiplicities,
colour factors are pre-installed by Pepper.
Beyond this, FORM is required to calculate them.
Pepper will do this automatically, as long as FORM is found in the `PATH`.

The following snippet provides an example of installing FORM yourself:
```bash
git clone https://github.com/vermaseren/form.git
cd form

FORM_ROOT="$HOME/.opt/form"

autoreconf -i
./configure --prefix="$FORM_ROOT" --enable-parform
make -j install

# make sure to export PATH such that Pepper can find the form executable at
# runtime
export PATH="$FORM_ROOT/bin:$PATH"
```

### Chili

Pepper has internal phase-space generators such as basic Chili and Rambo.
Alternatively, the standalone Chili library can be used
as an external generator.
Let us know if you need installation instructions
for using the standalone Chili with Pepper.

### Pyper

Pyper is the Python interface to Pepper, built using
[pybind11](https://github.com/pybind/pybind11). 
It allows users to make calls into the Pepper library directly from Python.

To build the python interface, simply install pybind11 into the environment
```bash
python -m pip install "pybind11[global]"
```
The `[global]` option is important since it installs the development headers
required for compilation.
Afterwards, build Pepper using the Python installation from your environment.
Finally, set the `PYTHONPATH` so Python can locate the compiled shared object.
```bash
# runtime
export PYTHONPATH=$PEPPER_ROOT/$(python -c "from distutils import sysconfig as sc; print(sc.get_python_lib(prefix='', plat_specific=True))"):$PYTHONPATH
```
Note that you will need to set `PEPPER_ROOT` first,
which is the desired Pepper installation path.
For an example, see the next section.

After completing these steps, you can import and use the Pyper module from
Python. An example which demonstrates using Pepper with PyTorch
can be found in `examples/using-python-bindings/main.py`.

## Building Pepper

Finally, with the above dependencies in place,
we can build and install Pepper itself.
The dependencies will be found and used automatically
when the environment is set up as described above.

```bash
git clone -b main git@gitlab.com:spice-mc/pepper.git
cd pepper

PEPPER_ROOT="$HOME/.opt/pepper"

cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$PEPPER_ROOT" \
        -DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=TRUE \
        $KOKKOS_OPTIONS

cmake --build build -j --target install

PATH="$PEPPER_ROOT/bin:$PATH"
```

```{note}
We force the use of an embedded installation of Kokkos
by providing the `-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=TRUE`,
which ensures that the `$KOKKOS_OPTIONS` can be passed on to configure Kokkos.
If an external installation of Kokkos was used,
passing `$KOKKOS_OPTIONS` would have no effect.
For more details,
see [Configuring Kokkos](../guides/kokkos.md).
```

You should now be able to run Pepper, and e.g. display its help using

```bash
pepper -h
```
