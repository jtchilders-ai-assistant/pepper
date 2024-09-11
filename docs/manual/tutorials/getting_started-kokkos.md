# Getting started (main Kokkos version)

These instructions cover installing Pepper and its dependencies.
While Kokkos is required, other packages such as LHAPDF are optional.

These instructions assume your environment has a reasonable compiler installed, e.g. g++ v11 or later, and a recent version of CMake, e.g. v3.17 or later.

There is an example [Build Script](https://gitlab.com/spice-mc/pepper/-/blob/main/scripts/build_pepper.sh?ref_type=heads) with configurable parameters on the top that will go through the process of building Kokkos, dependencies, and Pepper. You can run it using `bash build_pepper.sh <install-path>`.

## Kokkos installation

Pepper uses [Kokkos](https://github.com/kokkos/kokkos) to provide cross-platform support with parallel algorithm implementations. The [Kokkos Documentation](https://kokkos.github.io/kokkos-core-wiki/index.html) is a good source for their many CMake build flags, but we will present a few basic installation examples to get you started.

You will need to build Kokkos and Pepper for each hardware on which you intend to run. We will present instructions that help organize the different builds using the same source code directories, but it is up to the user to decide how best to organize.

### Installing Kokkos for CUDA devices

This section assumes the CUDA Toolkit (v11.8 or later) is available.

It is usually a good idea to use a tagged release.
In these instructions we'll build Kokkos v4.1.00.

``` bash
KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos

# uncomment only one ARCH_FLAG:
# set ARCH_FLAG for V100
ARCH_FLAG=Kokkos_ARCH_VOLTA70
# set ARCH_FLAG for A100
# ARCH_FLAG=Kokkos_ARCH_AMPERE80
# set ARCH_FLAG for H100
# ARCH_FLAG=Kokkos_ARCH_HOPPER80

KOKKOS_ROOT="$HOME/.opt/kokkos-$KOKKOS_TAG-$ARCH_FLAG"

cmake -S . -B build/$ARCH_FLAG \
      -DCMAKE_INSTALL_PREFIX="$KOKKOS_ROOT" \
      -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_CUDA=On -D$ARCH_FLAG=On \
      -DKokkos_ENABLE_CUDA_LAMBDA=On \
      -DKokkos_ENABLE_CUDA_CONSTEXPR=On \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DBUILD_SHARED_LIBS=ON

cmake --build build/$ARCH_FLAG -j --target install

# exporting this variable allows Pepper's configuration to find Kokkos
export KOKKOS_ROOT
```

In the CMake command you'll notice we had to use `Kokkos_ENABLE_CUDA`
and then tell Kokkos for which CUDA device to compile via our `ARCH_FLAG`.
In this case it was for `VOLTA70` for the V100 GPU,
but we can swap that out for other CUDA architectures.
All the flags are listed on the [Kokkos CMake Keywords](https://kokkos.github.io/kokkos-core-wiki/keywords.html) page.
We also have a few custom CUDA flags for Kokkos
that enable some CUDA functionality we need, like lambda and `constexpr` support.

Note that we install Kokkos to `$HOME/.opt/kokkos-$KOKKOS_TAG-$ARCH_FLAG`.
We will follow this convention in the snippets below, too,
but you can of course use any other place to install the tools.

### Installing Kokkos for CPUs with OpenMP threading

This installation uses the OpenMP built into GCC to run parallel portions of the code across multiple CPU cores. In the CUDA example, we can simply change from CUDA to OpenMP, and the architecture to whatever CPU you are using. In this example, we'll be running on an Intel Skylake so our `ARCH_FLAG` changes to `Kokkos_ARCH_SKX`.

``` bash
KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos

# set ARCH_FLAG for Intel Skylake
export ARCH_FLAG=Kokkos_ARCH_SKX

KOKKOS_ROOT="$HOME/.opt/kokkos-$KOKKOS_TAG-$ARCH_FLAG"

cmake -S . -B build/$ARCH_FLAG \
      -DCMAKE_INSTALL_PREFIX="$KOKKOS_ROOT" \
      -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_OPENMP=On -D$ARCH_FLAG=On
cmake --build build/$ARCH_FLAG -j --target install

# exporting this variable allows Pepper's configuration to find Kokkos
export KOKKOS_ROOT
```

### Installing Kokkos on AMD GPUs with HIP/ROCM

This installation uses the HIP/ROCM to run parallel portions of the code on AMD GPUs. We set the `ARCH_FLAG` to `Kokkos_ARCH_AMD_GFX90A` for MI250 usage.

``` bash
KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos

# set ARCH_FLAG for Intel Skylake
export ARCH_FLAG=Kokkos_ARCH_AMD_GFX90A

cmake -S . -B build/$ARCH_FLAG \
      -DCMAKE_INSTALL_PREFIX="$KOKKOS_ROOT" \
      -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_HIP=On -D$ARCH_FLAG=On \
      -DCMAKE_CXX_COMPILER=$(which hpcc) \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DBUILD_SHARED_LIBS=ON
cmake --build build/$ARCH_FLAG -j --target install

# exporting this variable allows Pepper's configuration to find Kokkos
export KOKKOS_ROOT
```

## Third party libraries

In the following we describe how optional external libraries are used by Pepper,
and provide compilation instructions for most of them.
Your mileage with these instructions might vary;
in doubt please refer to the manual of the respective package.

### Message Passing Interface (MPI)

Pepper uses MPI to utilize many CPU cores in parallel.
Excellent scaling has been shown for up to 1000 cores
on the Polaris system at ALCF {cite}`Bothmann:2023gew`.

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

Using `lhapdf install <pdf set name>`,
you can install the PDF set you would like to use
for your Pepper event generation.

For best performance when running on GPU,
you should install LHAPDF using its `kokkos_version` branch,
which will enable Pepper to evaluate PDF directly on the GPU.
Despite the name of the branch,
interfaces are provided for both Kokkos and native CUDA compilations.

To achieve best performance when using MPI,
LHAPDF needs to have been configured with `--enable-mpi`.
Then LHAPDF will load PDF sets only once for all ranks,
not on each rank individually.

The following snippet provides an example of installing LHAPDF yourself,
assuming that MPI is available
(if not, remove the `--enable-mpi` argument):
```bash
git clone -b kokkos_version https://gitlab.com/hepcedar/lhapdf.git
cd lhapdf

LHAPDF_ROOT="$HOME/.opt/lhapdf-kokkos_version"

autoreconf -i
./configure --prefix="$LHAPDF_ROOT" --enable-mpi
make -j install

PATH="$LHAPDF_ROOT/bin:$PATH"

# exporting this variable allows Pepper's configuration to find LHAPDF
export PKG_CONFIG_PATH="$(lhapdf-config --libdir)/pkgconfig:$PKG_CONFIG_PATH"

# install the PDF set used by your setup; in this case we install the default
# one used by Pepper
lhapdf install NNPDF30_nlo_as_0118.tar.gz
```

### FORM

For standard processes and jet multiplicities, color factors are pre-installed by Pepper.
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

Pepper has internal phase space generators such as Rambo and "Chili(basic)".
Alternatively, the standalone Chili library can be used
as an external generator.
Let us know if you need installation instructions for using Chili with Pepper.

### PyBind11

Pepper has a pybind11 interface that allows users to make calls into the library from Python. For the python interface to be built, simply build Pepper with a python installation included in the environment which has pybind11 installed. Pybind11 is easy to install using `python -m pip install "pybind11[global]"`. Note the `[global]` piece is important because it installs the development header needed for compilation. 

## Building Pepper

Finally, with the above dependencies in place,
we can build and install Pepper itself.
The dependencies will be found and used automatically
when the environment is set up as described above.

```bash
git clone -b main git@gitlab.com:spice-mc/pepper.git
cd pepper

PEPPER_ROOT="$HOME/.opt/pepper-$ARCH_FLAG"

cmake -S . -B build/kokkos-$ARCH_FLAG -DCMAKE_INSTALL_PREFIX="$PEPPER_ROOT" -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
cmake --build build/kokkos-$ARCH_FLAG -j --target install

PATH="$PEPPER_ROOT/bin:$PATH"
```

NOTE: `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF` is included for the moment because without disabling `-flto` one gets linking collisions due to doubly defined symbols. 

You should now be able to run Pepper, and e.g. display its help using

```bash
pepper -h
```
