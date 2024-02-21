# Getting started (main Kokkos version)

These instructions cover installing Pepper and its dependencies.
While Kokkos is required, other packages such as LHAPDF are optional.

These instructions assume your environment has a reasonable compiler installed, e.g. g++ v11 or later, and a recent version of CMake, e.g. v3.17 or later.

There is an example [Build Script](https://gitlab.com/spice-mc/pepper/-/blob/main/scripts/build_pepper.sh?ref_type=heads) with configurable parameters on the top that will go through the process of building Kokkos, dependencies, and Pepper. You can run it using `bash build_pepper.sh <install-path>`.

## Kokkos installation

Pepper uses [Kokkos](https://github.com/kokkos/kokkos) to provide cross-platform support with parallel algorithm implementations. The [Kokkos Documentation](https://kokkos.github.io/kokkos-core-wiki/index.html) is a good source for their many CMake build flags, but we will present a few basic installation examples to get you started.

You will need to build Kokkos and Pepper for each hardware on which you intend to run. We will present instructions that help organize the different builds using the same source code directories, but it is up to the user to decide how best to organize.

### Installing Kokkos for CUDA devices

This installation assumes the CUDA Toolkit (>=11.8) is available.

It is usually a good idea to use a tagged release. In these instructions we'll build Kokkos version 4.1.00.

``` bash
# clone tagged release of Kokkos
export KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos
# uncomment only one ARCH_FLAG
# set ARCH_FLAG for V100
# export ARCH_FLAG=Kokkos_ARCH_VOLTA70
# set ARCH_FLAG for A100
export ARCH_FLAG=Kokkos_ARCH_AMPERE80
# set ARCH_FLAG for H100
# export ARCH_FLAG=Kokkos_ARCH_HOPPER80

# uncomment only one BUILD_TYPE
export BUILD_TYPE=Release
# export BUILD_TYPE=DEBUG

cmake -S . -B build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
      -DKokkos_ENABLE_CUDA=On \
      -D$ARCH_FLAG=On \
      -DCMAKE_CXX_COMPILER=$(which g++) \
      -DCMAKE_CXX_STANDARD=17 \
      -DKokkos_ENABLE_CUDA_LAMBDA=On \
      -DKokkos_ENABLE_CUDA_CONSTEXPR=On

make -C build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE -j install
export KOKKOS_HOME=$PWD/install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE
```

In the CMake command you'll notice we had to `ENABLE_CUDA` and then tell Kokkos for which CUDA device to compile via our `ARCH_FLAG`. In this case it was for `AMPERE80` for the A100, but we can swap that out for other CUDA architectures. All the flags are listed on the [Kokkos CMake Keywords](https://kokkos.github.io/kokkos-core-wiki/keywords.html) page. We also have a few custom CUDA flags for Kokkos that enable some CUDA functionality we need, like lambda support and `constexpr`.

### Installing Kokkos for CPUs with OpenMP threading

This installation uses the OpenMP built into GCC to run parallel portions of the code across multiple CPU cores. In the CUDA example, we can simply change from CUDA to OpenMP, and the architecture to whatever CPU you are using. In this example, we'll be running on an Intel Skylake so our `ARCH_FLAG` changes to `Kokkos_ARCH_SKX`.

``` bash
# clone tagged release of Kokkos
export KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos
# set ARCH_FLAG for Intel Skylake
export ARCH_FLAG=Kokkos_ARCH_SKX

# uncomment only one BUILD_TYPE
export BUILD_TYPE=Release
# export BUILD_TYPE=DEBUG

cmake -S . -B build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
      -DKokkos_ENABLE_OPENMP=On \
      -D$ARCH_FLAG=On \
      -DCMAKE_CXX_COMPILER=$(which g++) \
      -DCMAKE_CXX_STANDARD=17

make -C build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE -j install
export KOKKOS_HOME=$PWD/install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE
```

### Installing Kokkos on AMD GPUs with HIP/ROCM

This installation uses the HIP/ROCM to run parallel portions of the code on AMD GPUs. We can enable HIP and change the `ARCH_FLAG` to `Kokkos_ARCH_AMD_GFX90A` for MI250.

``` bash
# clone tagged release of Kokkos
export KOKKOS_TAG=4.1.00
git clone -b $KOKKOS_TAG https://github.com/kokkos/kokkos.git
cd kokkos
# set ARCH_FLAG for Intel Skylake
export ARCH_FLAG=Kokkos_ARCH_AMD_GFX90A

# uncomment only one BUILD_TYPE
export BUILD_TYPE=Release
# export BUILD_TYPE=DEBUG

cmake -S . -B build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
      -DKokkos_ENABLE_HIP=On \
      -D$ARCH_FLAG=On \
      -DCMAKE_CXX_COMPILER=$(which hpcc) \
      -DCMAKE_CXX_STANDARD=17

make -C build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE -j install
export KOKKOS_HOME=$PWD/install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE
```

### Add Kokkos to your environment

These will need to be added to your environment to build against Kokkos:
```bash
export CMAKE_PREFIX_PATH=$KOKKOS_HOME/lib64/cmake/Kokkos:$CMAKE_PREFIX_PATH
export PATH=$KOKKOS_HOME/bin:$PATH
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

To achieve best performance,
and combine all events generated across all MPI nodes into a single output file,
HDF5 needs to be configured with `--enable-parallel`.

If you must install HDF5 yourself, ensure you are using the correct MPI installation or you may not get the performance you expect.

The following snippet provides an example of installing HDF5 yourself:
```bash
git clone -b hdf5-1_14_2 https://github.com/HDFGroup/hdf5.git 
cd hdf5

./configure --prefix=$PWD/install --enable-parallel --enable-parallel-tools

make -j install
export HDF5_PATH="$PWD/install"
export PATH="$PATH:$HDF5_PATH/bin"
```

### LHAPDF

Pepper uses the LHAPDF library to evaluate parton density functions (PDF).

You will need to install the PDF set used by your setup via LHAPDF, e.g. using `lhapdf install <pdf set name>`.

For best performance, you can use the `kokkos_version` branch of LHAPDF, which will enable Pepper to evaluate PDF on the GPU for best performance.

The following snippet provides an example of installing LHAPDF yourself:
```bash
git clone -b kokkos_version https://gitlab.com/hepcedar/lhapdf.git
cd lhapdf

autoreconf -i --force
./configure --prefix=$PWD/install --enable-mpi

make -j install
export LHAPDF_HOME=$PWD/install
export PKG_CONFIG_PATH=$LHAPDF_HOME/lib/pkgconfig:$PKG_CONFIG_PATH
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

autoreconf -i
./configure --prefix=$PWD/install --enable-parform

make -j install
export FORM_HOME=$PWD/install
export PATH=$FORM_HOME/bin:$PATH
```

### Chili

Pepper has internal phase space generators such as Rambo and "Chili(mild)".
Alternatively, the standalone `Chili` library can be used.
We will provide installation instructions soon.

## Building Pepper

Finally, we can build and install Pepper. The external packages will be found and used automatically when the environment is set up as described above.

```bash
git clone -b main git@gitlab.com:spice-mc/pepper.git
cd pepper

export BUILD_TYPE=Release

cmake -S . -B build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE

make -C build/kokkos-$KOKKOS_TAG/$ARCH_FLAG/$BUILD_TYPE -j install
export PATH=$FORM_HOME/bin:$PATH
```
