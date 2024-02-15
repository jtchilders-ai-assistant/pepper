# Getting started (native version)

These instructions cover installing Pepper and its dependencies
for native serial running on a CPU
or native parallel running on CUDA devices.

These instructions assume your environment has a reasonable compiler installed, e.g. g++ v11 or later, and a recent version of CMake, e.g. v3.17 or later.

There is an example [Build Script](https://gitlab.com/spice-mc/pepper/-/blob/main/scripts/build_pepper.sh?ref_type=heads) with configurable parameters on the top that will go through the process of building the dependencies and Pepper. You can run it using `bash build_pepper.sh <install-path>`.

## Third party libraries

Some things, like MPI or Parallel HPDF5, are best when they are provided by the local system admins. For instance, if you are going to run with MPI on a large HPC system, you want to pull MPI from the system installations, not install them yourself as you will not get the proper performance. If you must install HPDF5 ensure you are using the correct MPI installations or you may not get the performance you expect.

### LHAPDF

```bash
# NOTE: The kokkos version tag of LHAPDF also includes interfaces for both CUDA and Kokkos
git clone -b kokkos_version https://gitlab.com/hepcedar/lhapdf.git
cd lhapdf
autoreconf -i --force
./configure --prefix=$PWD/install --disable-python --enable-mpi
make -j install
export LHAPDF_HOME=$PWD/install
export PKG_CONFIG_PATH=$LHAPDF_HOME/lib/pkgconfig:$PKG_CONFIG_PATH
wget https://lhapdfsets.web.cern.ch/current/NNPDF30_nlo_as_0118.tar.gz -O- | tar xz -C $LHAPDF_HOME/share/LHAPDF
```

### FORM

For standard processes and jet multiplicities, color factors are pre-installed by Pepper.
Beyond this, FORM is required to calculate them.
Pepper will do this automatically, as long as FORM is found in the `PATH`.

```bash
git clone https://github.com/vermaseren/form.git
cd form
autoreconf -i
./configure --prefix=$PWD/install --enable-parform
make -j install
export FORM_HOME=$PWD/install
export PATH=$FORM_HOME/bin:$PATH
```

### HPDF5

```bash
git clone https://github.com/HDFGroup/hdf5.git -b hdf5-1_14_2
cd hdf5
# here we grab mpi from our environment so ensure it has been setup prior to execution
./configure --prefix=$PWD/install CC=$(which mpicc) CXX=$(which mpicxx) --enable-parallel --enable-parallel-tools
make -j install
export HDF5_HOME=$PWD/install
export PATH=$HDF5_HOME/bin:$PATH
export LD_LIBRARY_PATH=$HDF5_HOME/lib:$LD_LIBRARY_PATH
```

### Chili

Pepper has internal phase space generators such as Rambo and "Chili(light)".
Alternatively, the standalone `Chili` library can be used.
We will provide installation instructions soon.

## Building Pepper

Finally, we can build and install Pepper. The external packages will be found and used automatically when the environment is set up as described above.

If the CUDA Toolkit (>=11.8) is included in the `PATH` and `LD_LIBRARY_PATH`,
Pepper finds it automatically during configuration and compiles for running on CUDA GPU.
If there is no CUDA in the environment, Pepper will compile for running serially on the CPU.
The automatic configuration for CUDA can be explicitly disabled
by adding `-DPEPPER_CUDA_DISABLED=1` to the `cmake` invocation below.

```bash
git clone -b native git@gitlab.com:spice-mc/pepper.git
cd pepper

export BUILD_TYPE=Release

cmake -S . -B build/native/$BUILD_TYPE \
      -DCMAKE_INSTALL_PREFIX=install/native/$BUILD_TYPE

make -C build/native/$BUILD_TYPE -j install
```
