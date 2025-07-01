###########################################################
# Usage: bash scripts/build_pepper.sh <install-dir>       #
#   Ensure you have your environment setup with proper    #
#   compilers and drivers for your target architecture.   #
###########################################################
# Disclaimer: this is meant to give an example of how to  #
#   build a pepper environment, but it is not failproof.  #
###########################################################

# install in provided path or in current path
export TARGET_DIR=$1
if [ "$#" -ne 1 ]; then
   export TARGET_DIR=$(pwd -LP)
fi
START_DIR=$(pwd -LP)
echo Installing in path: $TARGET_DIR

mkdir -p $TARGET_DIR

cd "$TARGET_DIR" || exit 1

export LOGDIR=$TARGET_DIR/build_logs
mkdir -p $LOGDIR

##############
## SETTINGS ##
##############


# Compiler settings (choose one):
# A) generic GCC
CC=$(which gcc)
CXX=$(which g++)
# B) possible alternative on AMD systems:
# CC=$(which hipcc)
# CXX=$(which hipcc)
# C) possible alternative on Cray systems:
# CC=$(which cc)
# CXX=$(which CC)
# D) possible alternative on Intel systems:
# CC=$(which icx)
# CXX=$(which icpx)


# MPI Related settings
MPI_ENABLED=0
MPI_CC=NONE
MPI_CXX=NONE
if which mpicxx > /dev/null 2>&1; then
   echo Enabling MPI
   MPI_ENABLED=1
   # Choose one:
   # A) Standard MPI install
   MPI_CC=$(which mpicc)
   MPI_CXX=$(which mpicxx)
   # B) possible alternative on Cray systems:
   # MPI_CC=$(which cc)
   # MPI_CXX=$(which CC)
fi

# KOKKOS Related settings
KOKKOS_TAG=4.3.01
KOKKOS_BUILD=DEBUG
KOKKOS_URL=https://github.com/kokkos/kokkos.git

# Enable Sofware Framework (choose one):
# A) Enable CUDA
KOKKOS_ENABLED=Kokkos_ENABLE_CUDA
# B) Enable HIP
# KOKKOS_ENABLED=Kokkos_ENABLE_HIP
# C) Enable OpenMP
# KOKKOS_ENABLED=Kokkos_ENABLE_OPENMP
# more available on Kokkos website

# Enable Architecture (choose one):
# A) NVidia H100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_HOPPER90
# B) NVidia A100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_AMPERE80
# C) NVidia V100
KOKKOS_ARCH_FLAG=Kokkos_ARCH_VOLTA70
# D) AMD MI250
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_VEGA90A
# E) AMD MI100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_VEGA908
# F) Intel Skylake
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_SKX
# more available on Kokkos website

# Some need extra flags needed for some software frameworks
NO_EXTRA_FLAGS=
CUDA_EXTRA_FLAGS="-DKokkos_ENABLE_CUDA_LAMBDA=On \
                  -DKokkos_ENABLE_CUDA_CONSTEXPR=On"
HIP_EXTRA_FLAGS="-DCMAKE_CXX_COMPILER=$CXX \
                 -DCMAKE_CXX_FLAGS=\"--gcc-toolchain=/soft/compilers/gcc/12.2.0/x86_64-suse-linux\""
# Set this to HIP_EXTRA_FLAGS or CUDA_EXTRA_FLAGS 
#   or NO_EXTRA_FLAGS depending on your build
EXTRA_FLAGS="$CUDA_EXTRA_FLAGS -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF"

# select packages to install (!= 0 to enable)
INSTALL_FORM=1
INSTALL_HDF5=1
INSTALL_LHAPDF=1

# HDF5 Related settings
HDF5_VERSION=1_14_2

# FORM Related settings
FORM_VERSION=v4.3.1

# PEPPER Related settings
PEPPER_VERSION=41-add-api-for-ml-applications



# sometimes autoconf is not available so try installing it
INSTALL_AUTOCONF=0
if ! which autoconf > /dev/null && ([ "$INSTALL_LHAPDF" -ne 0 ] || [ "$INSTALL_HDF5" -ne 0 ] || [ "$INSTALL_FORM" -ne 0 ]); then
   INSTALL_AUTOCONF=1
fi
AUTOCONF_VERSION=2.71

# Function to ensure directory exists and is not empty
ensure_dir() {
    if [ ! -d "$1" ]; then
        git clone "$2" -b "$3" "$1"
        check_exit_status "git clone $3"
    fi
}

# function for checking exit status
check_exit_status() {
   EXIT_STATUS=$?
   COMMAND_NAME=$1
   
   if [ $EXIT_STATUS -ne 0 ]; then
      echo "$COMMAND_NAME failed with exit status: $EXIT_STATUS"
      exit $EXIT_STATUS
   fi
}

# common build/install relative paths
BUILD_DIR=build/kokkos-$KOKKOS_TAG/$KOKKOS_ARCH_FLAG/$KOKKOS_BUILD
INSTALL_DIR=$TARGET_DIR/install/kokkos-$KOKKOS_TAG/$KOKKOS_ARCH_FLAG/$KOKKOS_BUILD

####################
## install Kokkos ##
####################

# Base directory for Kokkos
KOKKOS_DIR="$TARGET_DIR/kokkos"
KOKKOS_BUILD_DIR="$KOKKOS_DIR/$BUILD_DIR"
KOKKOS_INSTALL_DIR="$INSTALL_DIR"

# Ensure the Kokkos directory is ready
ensure_dir "$KOKKOS_DIR" "$KOKKOS_URL" "$KOKKOS_TAG" 1> $LOGDIR/kokkos_git.stdout.txt 2> $LOGDIR/kokkos_git.stderr.txt

cd "$KOKKOS_DIR"

echo Installing Kokkos ARCH=$KOKKOS_ARCH_FLAG
# Check if Kokkos is already installed by looking for the binary
if [ ! -f "$KOKKOS_INSTALL_DIR/lib64/libkokkoscore.a" ]; then
   echo Installing Kokkos=$INSTALL_DIR
   {  

      # patch kokkos
      wget https://raw.githubusercontent.com/jtchilders/python_kokkos_tests/main/extern/kokkos_4_3_00.patch
      # apply patch
      git apply kokkos_4_3_00.patch

      echo Kokkos CMAKE command:
      echo cmake -S . -B $KOKKOS_BUILD_DIR \
      -DCMAKE_INSTALL_PREFIX=$KOKKOS_INSTALL_DIR \
      -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
      -DCMAKE_CXX_STANDARD=17 \
      -D$KOKKOS_ARCH_FLAG=ON \
      -D$KOKKOS_ENABLED=ON \
      $EXTRA_FLAGS \
      -DCMAKE_CXX_COMPILER=$CXX \
      -DCMAKE_C_COMPILER=$CC

      cmake -S . -B $KOKKOS_BUILD_DIR \
      -DCMAKE_INSTALL_PREFIX=$KOKKOS_INSTALL_DIR \
      -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
      -DCMAKE_CXX_STANDARD=17 \
      -D$KOKKOS_ARCH_FLAG=ON \
      -D$KOKKOS_ENABLED=ON \
      $EXTRA_FLAGS \
      -DCMAKE_CXX_COMPILER=$CXX \
      -DCMAKE_C_COMPILER=$CC
      check_exit_status "kokkos cmake"
      
      make -C $KOKKOS_BUILD_DIR -j install
      check_exit_status "kokkos make"

      # echo "export KOKKOS_HOME=$KOKKOS_INSTALL_DIR" > setup.sh
      # echo "export CMAKE_PREFIX_PATH=\$KOKKOS_HOME/lib64/cmake/Kokkos:\$CMAKE_PREFIX_PATH" >> setup.sh
      # echo "export CPATH=\$KOKKOS_HOME/include:\$CPATH" >> setup.sh
      # echo "export PATH=\$KOKKOS_HOME/bin:\$PATH" >> setup.sh
      # echo "export LD_LIBRARY_PATH=\$KOKKOS_HOME/lib64:\$LD_LIBRARY_PATH" >> setup.sh
      # source setup.sh
   } 1> $LOGDIR/kokkos.stdout.txt 2> $LOGDIR/kokkos.stderr.txt
else
      echo "Kokkos $INSTALL_DIR is already installed."
fi
# add Kokkos to the environment
export KOKKOS_HOME=$KOKKOS_INSTALL_DIR
export CMAKE_PREFIX_PATH=$KOKKOS_INSTALL_DIR/lib64/cmake/Kokkos:$CMAKE_PREFIX_PATH
export CPATH=$KOKKOS_INSTALL_DIR/include:$CPATH
export PATH=$KOKKOS_INSTALL_DIR/bin:$PATH
export LD_LIBRARY_PATH=$KOKKOS_INSTALL_DIR/lib64:$LD_LIBRARY_PATH


cd "$TARGET_DIR" || exit 1
#######################
## install Autoconf  ##
#######################
if [ "$INSTALL_AUTOCONF" -ne 0 ]; then
   # Define the installation directory
   AUTOCONF_INSTALL_DIR=$INSTALL_DIR
   # Check if Autoconf is already installed by looking for the binary
   if [ ! -f "$AUTOCONF_INSTALL_DIR/bin/autoconf" ]; then
      echo Installing Autoconf $AUTOCONF_VERSION
      {
         wget https://ftp.gnu.org/gnu/autoconf/autoconf-$AUTOCONF_VERSION.tar.gz
         check_exit_status "autoconf wget"
         tar xf autoconf-$AUTOCONF_VERSION.tar.gz
         cd autoconf-$AUTOCONF_VERSION
         ./configure --prefix=$AUTOCONF_INSTALL_DIR
         check_exit_status "autoconf configure"
         make -j install
         check_exit_status "autoconf make"
         # echo "export AUTOCONF_PATH=$AUTOCONF_INSTALL_DIR" > setup.sh
         # echo "export PATH=\$PATH:\$AUTOCONF_PATH/bin" >> setup.sh
         # source setup.sh
      } 1> $LOGDIR/autoconf.stdout.txt 2> $LOGDIR/autoconf.stderr.txt
   else
      echo "Autoconf $AUTOCONF_VERSION is already installed."
   fi

   # add Autoconf to the environment
   export PATH=$AUTOCONF_INSTALL_DIR/bin:$PATH
fi


cd "$TARGET_DIR" || exit 1

#######################
## install HDF5      ##
#######################
if [ "$INSTALL_HDF5" -ne 0 ]; then
   # Define the installation directory for HDF5
   HDF5_DIR=$TARGET_DIR/hdf5
   HDF5_INSTALL_DIR=$INSTALL_DIR
   # Check if HDF5 is already installed by looking for the h5cc binary or other relevant binaries
   if [ ! -f "$HDF5_INSTALL_DIR/bin/h5cc" ]; then
      echo Installing HDF5 $HDF5_VERSION
      {
         git clone https://github.com/HDFGroup/hdf5.git -b hdf5-$HDF5_VERSION
         check_exit_status "hdf5 git clone"
         cd hdf5
         if [ "$MPI_ENABLED" -ne 0 ]; then
            ./configure --prefix=$HDF5_INSTALL_DIR --enable-parallel --enable-parallel-tools
         else
            ./configure --prefix=$HDF5_INSTALL_DIR CC=$CC CXX=$MPI_CXX
         fi
         check_exit_status "hdf5 configure"
         make -j install
         check_exit_status "hdf5 make"
         # echo "export HDF5_PATH=$HDF5_INSTALL_DIR" > setup.sh
         # echo "export PATH=\$PATH:\$HDF5_PATH/bin" >> setup.sh
         # echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:\$HDF5_PATH/lib" >> setup.sh
         # source setup.sh
      } 1> $LOGDIR/hdf5.stdout.txt 2> $LOGDIR/hdf5.stderr.txt
   else
      echo "HDF5 $HDF5_VERSION is already installed."
   fi

   # add HDF5 to the environment
   export PATH=$HDF5_PATH/bin:$PATH
   export LD_LIBRARY_PATH=$HDF5_PATH/lib:$LD_LIBRARY_PATH
fi


cd "$TARGET_DIR" || exit 1

#######################
## install LHAPDF    ##
#######################
if [ "$INSTALL_LHAPDF" -ne 0 ]; then
   # Define the installation directory for LHAPDF
   LHAPDF_DIR=$TARGET_DIR/lhapdf
   LHAPDF_INSTALL_DIR=$INSTALL_DIR
   # Check if LHAPDF is already installed by looking for a specific binary or library
   if [ ! -f "$LHAPDF_INSTALL_DIR/bin/lhapdf-config" ]; then
      echo Installing LHAPDF kokkos_version
      {
         git clone https://gitlab.com/hepcedar/lhapdf.git -b kokkos_version
         check_exit_status "lhapdf git clone"
         cd lhapdf
         autoreconf -i --force
         check_exit_status "lhapdf autoreconf"
         if [ "$MPI_ENABLED" -ne 0 ]; then
            ./configure --prefix=$LHAPDF_INSTALL_DIR --disable-python --enable-mpi
         else
            ./configure --prefix=$LHAPDF_INSTALL_DIR --disable-python
         fi
         check_exit_status "lhapdf configure"
         make -j install
         check_exit_status "lhapdf make"
         wget https://lhapdfsets.web.cern.ch/current/NNPDF30_nlo_as_0118.tar.gz -O- | tar xz -C $LHAPDF_INSTALL_DIR/share/LHAPDF

         # echo "export LHAPDF_PATH=$LHAPDF_INSTALL_DIR" > setup.sh
         # echo "export PKG_CONFIG_PATH=\$PKG_CONFIG_PATH:\$LHAPDF_PATH/lib/pkgconfig" >> setup.sh
         # source setup.sh
      } 1> $LOGDIR/lhapdf.stdout.txt 2> $LOGDIR/lhapdf.stderr.txt
   else
      echo "LHAPDF kokkos_version is already installed."
   fi

   # add LHAPDF to the environment
   export PKG_CONFIG_PATH=$LHAPDF_INSTALL_DIR/lib/pkgconfig:$PKG_CONFIG_PATH
fi


cd "$TARGET_DIR" || exit 1


#######################
## install form      ##
#######################
if [ "$INSTALL_FORM" -ne 0 ]; then
   # Define the installation directory for form
   FORM_DIR=$TARGET_DIR/form
   FORM_INSTALL_DIR=$INSTALL_DIR
   # Check if form is already installed by looking for a specific binary, such as `form`
   if [ ! -f "$FORM_INSTALL_DIR/bin/form" ]; then
      echo Installing form $FORM_VERSION
      {
         git clone https://github.com/vermaseren/form.git -b $FORM_VERSION
         check_exit_status "form git clone"
         cd form
         autoreconf -i
         ./configure --prefix=$FORM_INSTALL_DIR CC=$CC CXX=$CXX
         check_exit_status "form configure"
         make -j install
         check_exit_status "form make"
         # echo "export FORM_PATH=$FORM_INSTALL_DIR" > setup.sh
         # echo "export PATH=\$PATH:\$FORM_PATH/bin" >> setup.sh
         # echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:\$FORM_PATH/lib" >> setup.sh
         # source setup.sh
      } 1> $LOGDIR/form.stdout.txt 2> $LOGDIR/form.stderr.txt
   else
      echo "Form $FORM_VERSION is already installed."
   fi

   # add form to the environment
   export PATH=$FORM_INSTALL_DIR/bin:$PATH
   export LD_LIBRARY_PATH=$FORM_INSTALL_DIR/lib:$LD_LIBRARY_PATH
fi



cd "$TARGET_DIR" || exit 1

######################
## install Pepper   ##
######################
echo Installing pepper $PEPPER_VERSION
{
   git clone https://gitlab.com/spice-mc/pepper.git -b $PEPPER_VERSION
   check_exit_status "pepper git clone"
   cd pepper
   sed -i 's\option(BUILD_SHARED_LIBS "Build using shared libraries" ON)\\g' src/CMakeLists.txt
   cmake -S . -B build/kokkos-$KOKKOS_TAG/$KOKKOS_BUILD \
      -DCMAKE_INSTALL_PREFIX=install/kokkos-$KOKKOS_TAG/$KOKKOS_BUILD \
      -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
      -DCMAKE_CXX_COMPILER=$CXX \
      -DPEPPER_VCL_DISABLED=1 \
      $EXTRA_FLAGS
   check_exit_status "pepper cmake"

# Base directory for Kokkos
PEPPER_DIR="$TARGET_DIR/pepper"
PEPPER_BUILD_DIR="$PEPPER_DIR/$BUILD_DIR"
PEPPER_INSTALL_DIR="$INSTALL_DIR"

ensure_dir "$PEPPER_DIR" https://gitlab.com/spice-mc/pepper.git "$PEPPER_VERSION" 1> $LOGDIR/pepper_git.stdout.txt 2> $LOGDIR/pepper_git.stderr.txt

cd $PEPPER_DIR

if [ ! -f "$PEPPER_INSTALL_DIR/bin/pepper" ]; then
   echo Installing pepper $PEPPER_INSTALL_DIR
   {
      sed -i 's\option(BUILD_SHARED_LIBS "Build using shared libraries" ON)\\g' src/CMakeLists.txt

      echo PEPPER CMAKE command:
      echo cmake -S . -B $PEPPER_BUILD_DIR \
         -DCMAKE_INSTALL_PREFIX=$PEPPER_INSTALL_DIR \
         -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
         -DCMAKE_CXX_COMPILER=$CXX \
         -DPEPPER_VCL_DISABLED=1 \
         $EXTRA_FLAGS \
         "${CRAY_EXTRA_FLAGS[@]}"

      cmake -S . -B $PEPPER_BUILD_DIR \
         -DCMAKE_INSTALL_PREFIX=$PEPPER_INSTALL_DIR \
         -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
         -DCMAKE_CXX_COMPILER=$CXX \
         -DPEPPER_VCL_DISABLED=1 \
         $EXTRA_FLAGS \
         "${CRAY_EXTRA_FLAGS[@]}"
      check_exit_status "pepper cmake"

      make -C $PEPPER_BUILD_DIR -j install
      check_exit_status "pepper make"
      # echo "export PEPPER_PATH=$PEPPER_INSTALL_DIR" > setup.sh
      # echo "export PATH=\$PATH:\$PEPPER_PATH/bin" >> setup.sh
      # echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:\$PEPPER_PATH/lib64" >> setup.sh
      # source setup.sh
   } 1> $LOGDIR/pepper.stdout.txt 2> $LOGDIR/pepper.stderr.txt
else
   echo "Pepper $PEPPER_INSTALL_DIR is already installed."
fi

# add pepper to the environment
export PATH=$PEPPER_INSTALL_DIR/bin:$PATH
export LD_LIBRARY_PATH=$PEPPER_INSTALL_DIR/lib64:$LD_LIBRARY_PATH

cd "$TARGET_DIR" || exit 1


# create a setup file that sets PATH, LD_LIBRARY_PATH, CMAKE_PREFIX_PATH, KOKKOS_HOME
# but takes one command line argument which specifies the path string for the 
# kokkos version, architecture, and build type
cat << EOF > $TARGET_DIR/setup.sh
export INSTALL_VERSION=\$1
BASEDIR=$TARGET_DIR
if [ "\$#" -ne 1 ]; then
   export INSTALL_VERSION=kokkos-$KOKKOS_TAG/$KOKKOS_ARCH_FLAG/$KOKKOS_BUILD
fi
export PEPPER_INSTALL_DIR=\$BASEDIR/install/\$INSTALL_VERSION
export PATH=\$PEPPER_INSTALL_DIR/bin:\$PATH
export LD_LIBRARY_PATH=\$PEPPER_INSTALL_DIR/lib64:\$PEPPER_INSTALL_DIR/lib:\$LD_LIBRARY_PATH
export CMAKE_PREFIX_PATH=\$PEPPER_INSTALL_DIR/lib64/cmake/Kokkos:\$CMAKE_PREFIX_PATH
export PYTHONPATH=\$PEPPER_INSTALL_DIR/lib64/python\$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')/site-packages:\$PYTHONPATH
EOF
