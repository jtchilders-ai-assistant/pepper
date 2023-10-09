
# Check if the number of arguments is equal to 1
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <install-dir>"
    exit 1
fi

set -e

# function for checking exit status
check_exit_status() {
    EXIT_STATUS=$?
    COMMAND_NAME=$1
    
    if [ $EXIT_STATUS -ne 0 ]; then
        echo "$COMMAND_NAME failed with exit status: $EXIT_STATUS"
        exit $EXIT_STATUS
    fi
}

# Store the starting directory
START_DIR=$(pwd)

# Store the target directory
TARGET_DIR=$1

# Create the target directory if it doesn't exist
mkdir -p $TARGET_DIR
# get absolute path for TARGET_DIR
TARGET_DIR=$(cd $TARGET_DIR && pwd)
echo Installing Pepper environment here: $TARGET_DIR

export LOGDIR=$TARGET_DIR/build_logs
mkdir -p $LOGDIR

# Change to the target directory
cd "$TARGET_DIR" || exit 1

echo Loading base modules for ONEAPI
# load needed modules
ONEAPI_VERSION=2023.05.15.007
echo Loading base modules for ONEAPI $ONEAPI_VERSION
module load oneapi/eng-compiler/$ONEAPI_VERSION
# module load kokkos/$ONEAPI_VERSION/eng-compiler/sycl_intel_aot
module load spack cmake

# need network access
export https_proxy=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128

# install Kokkos
echo Installing Kokkos
{
    git clone git@github.com:kokkos/kokkos.git -b develop

    cd kokkos
    mkdir build
    cd build
    # kokkos                                                                                                                                                                                                                                           
    cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_FLAGS="-Wno-tautological-constant-compare -fp-model=precise" \
    -DCMAKE_CXX_EXTENSIONS=OFF \
    -DKokkos_ARCH_INTEL_PVC=ON \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_SYCL=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH:BOOL=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH:BOOL=ON \
    -DCMAKE_INSTALL_PREFIX=$TARGET_DIR/kokkos/install \
    ../

    make -j install

    export KOKKOS_HOME=$TARGET_DIR/kokkos/install
    export CMAKE_PREFIX_PATH=$KOKKOS_HOME/lib64/cmake/Kokkos:$CMAKE_PREFIX_PATH
    export CPATH=$KOKKOS_HOME/include:$CPATH
} 1> $LOGDIR/kokkos.stdout.txt 2> $LOGDIR/kokkos.stderr.txt

cd "$TARGET_DIR" || exit 1

# install autoconf tools
echo Installing Autoconf tools
{
    wget https://ftp.gnu.org/gnu/autoconf/autoconf-2.71.tar.gz
    tar xf autoconf-2.71.tar.gz
    cd autoconf-2.71
    ./configure --prefix=$PWD/install
    check_exit_status "autoconf configure"
    make -j install
    check_exit_status "autoconf make"
} 1> $LOGDIR/autoconf.stdout.txt 2> $LOGDIR/autoconf.stderr.txt
export PATH=$TARGET_DIR/autoconf-2.71/install/bin:$PATH
cd "$TARGET_DIR" || exit 1

# install HDF5
echo Installing HDF5
{
    git clone https://github.com/HDFGroup/hdf5.git -b hdf5-1_14_2
    cd hdf5
    ./configure --prefix=$PWD/install CC=$(which mpicc) CXX=$(which mpicxx) --enable-parallel --enable-parallel-tools
    check_exit_status "hdf5 configure"
    make -j install
    check_exit_status "hdf5 make"
    echo "export HDF5_PATH=$PWD/install" > setup.sh
    echo "export PATH=\$PATH:\$HDF5_PATH/bin" >> setup.sh
    echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:\$HDF5_PATH/lib" >> setup.sh
} 1> $LOGDIR/hdf5.stdout.txt 2> $LOGDIR/hdf5.stderr.txt

source $TARGET_DIR/hdf5/setup.sh

cd "$TARGET_DIR" || exit 1

# install LHAPDF
echo Installing LHAPDF
{
    git clone https://gitlab.com/hepcedar/lhapdf.git
    cd lhapdf
    autoreconf -i --force
    check_exit_status "lhapdf autoreconf"
    ./configure --prefix=$PWD/install --disable-python
    check_exit_status "lhapdf configure"
    make -j install
    check_exit_status "lhapdf make"
    wget https://lhapdfsets.web.cern.ch/current/NNPDF30_nlo_as_0118.tar.gz -O- | tar xz -C $TARGET_DIR/lhapdf/install/share/LHAPDF

    echo "export LHAPDF_PATH=$PWD/install" > setup.sh
    echo "export PKG_CONFIG_PATH=/$PKG_CONFIG_PATH:\$LHAPDF_PATH/lib/pkgconfig" >> setup.sh
} 1> $LOGDIR/lhapdf.stdout.txt 2> $LOGDIR/lhapdf.stderr.txt
source $TARGET_DIR/lhapdf/setup.sh

cd "$TARGET_DIR" || exit 1

# install form
echo Installing form
{
    git clone https://github.com/vermaseren/form.git -b v4.3.1
    cd form
    autoreconf -i
    check_exit_status "form autoreconf"
    ./configure --prefix=$PWD/install CC=$(which icx) CXX=$(which icpx)
    check_exit_status "form configure"
    make -j install
    check_exit_status "form make"
    echo "export FORM_PATH=$PWD/install" > setup.sh
    echo "export PATH=\$PATH:\$FORM_PATH/bin" >> setup.sh
} 1> $LOGDIR/form.stdout.txt 2> $LOGDIR/form.stderr.txt
source $TARGET_DIR/form/setup.sh

cd "$TARGET_DIR" || exit 1

# install needed data files
tar xf /lus/gila/projects/Aurora_deployment/parton/pepper_dev/colorfiles.tgz
tar xf /lus/gila/projects/Aurora_deployment/parton/pepper_dev/pepper_cache.tgz

# customize run card
cat <<EOF > pepper.ini
[main]
process = g g -> t tb
; batch_size = 4194304
batch_size = 256
n_batches = 10
seed = 12345
collision_energy = 14000
verbosity = info
; for ttb+jets
mu2 = H_T^2/2
; for Z+jets
; mu2 = H_Tp^2/2

[phase_space]
use_cached_results = false
cache_path = $TARGET_DIR/pepper_cache
integrator = Chili(basic)
; integrator = Rambo

; [phase_space.optimisation]
; n_nonzero_min =

[phase_space.chili]
num_s_channels   = 99
start_vegas_bins = 100
max_vegas_bins   = 100

[cuts]
jets.pt_min = 30
jets.nu_max = 5
jets.dR_min = 0.4
ll.m_min    = 66
ll.m_max    = 116

[events]
output_path = event_data.hdf5

[dev]
diagnostic_output_enabled = true
EOF


# dump setup script
cat <<EOF > $TARGET_DIR/setup.sh
export ONEAPI_VERSION=$ONEAPI_VERSION
module load oneapi/eng-compiler/\$ONEAPI_VERSION
module load spack cmake

SCRIPTPATH="\$( cd -- "\$(dirname "\$0")" >/dev/null 2>&1 ; pwd -P )"

export KOKKOS_HOME=\$SCRIPTPATH/kokkos/install
export CMAKE_PREFIX_PATH=\$KOKKOS_HOME/lib64/cmake/Kokkos:\$CMAKE_PREFIX_PATH
export CPATH=\$KOKKOS_HOME/include:\$CPATH

source \$SCRIPTPATH/hdf5/setup.sh
source \$SCRIPTPATH/lhapdf/setup.sh
source \$SCRIPTPATH/form/setup.sh
export PEPPER_DATA_PATH=\$SCRIPTPATH/colorfiles
EOF

# install pepper
echo Installing Pepper
#git clone --recursive git@gitlab.com:spice-mc/pepper.git
tar xf /lus/gila/projects/Aurora_deployment/parton/pepper_kokkos.tgz
cd pepper_kokkos
# git checkout kokkos
# remove “option(BUILD_SHARED_LIBS "Build using shared libraries" ON)” from src/CMakeLists.txt
sed -i 's\option(BUILD_SHARED_LIBS "Build using shared libraries" ON)\\g' src/CMakeLists.txt
check_exit_status "pepper sed"
cmake -S . -B build/kokkos/$ONEAPI_VERSION/eng-compiler/sycl_intel_aot/Release -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DKOKKOS_LHAPDF_DISABLED=1 -DVCL_DISABLED=1
check_exit_status "pepper cmake"
make -C build/kokkos/$ONEAPI_VERSION/eng-compiler/sycl_intel_aot/Release -j
check_exit_status "pepper make"


cd "$TARGET_DIR" || exit 1





