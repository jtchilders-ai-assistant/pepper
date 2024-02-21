# Getting started (native version)

These instructions cover installing Pepper and its dependencies
for native serial running on a CPU
or native parallel running on CUDA devices.

These instructions assume your environment has a reasonable compiler installed, e.g. g++ v11 or later, and a recent version of CMake, e.g. v3.17 or later.

There is an example [Build Script](https://gitlab.com/spice-mc/pepper/-/blob/main/scripts/build_pepper.sh?ref_type=heads) with configurable parameters on the top that will go through the process of building the dependencies and Pepper. You can run it using `bash build_pepper.sh <install-path>`.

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

To achieve best performance, and combine all events generated across all MPI nodes into a single output file,
HDF5 needs to have been configures with `--enable-parallel`.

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
# NOTE: The kokkos_version tag of LHAPDF includes interfaces for both CUDA and Kokkos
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

Pepper has internal phase space generators such as Rambo and "Chili(light)".
Alternatively, the standalone `Chili` library can be used.
We will provide installation instructions soon.

## Building Pepper

Finally, we can build and install Pepper. The external packages will be found and used automatically when the environment is set up as described above.

This installation assumes the CUDA Toolkit (>=11.8) is available.
Pepper then finds it automatically during configuration
and compiles for running on CUDA GPU.
If there is no CUDA in the environment,
Pepper will compile for running serially on the CPU.
The automatic configuration for CUDA can be explicitly disabled
by adding `-DPEPPER_CUDA_DISABLED=1` to the `cmake` invocation below.

```bash
git clone -b native git@gitlab.com:spice-mc/pepper.git
cd pepper

export BUILD_TYPE=Release

cmake -S . -B build/native/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/native/$BUILD_TYPE

make -C build/native/$BUILD_TYPE -j install
export PATH=$FORM_HOME/bin:$PATH
```
