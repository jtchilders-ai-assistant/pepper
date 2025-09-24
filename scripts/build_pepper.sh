#!/bin/bash

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson
# SPDX-FileCopyrightText: © 2025 Carla Lopez
# SPDX-FileCopyrightText: © 2025 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

###########################################################
# Usage: bash scripts/build_pepper.sh <install-dir>       #
#   Ensure you have your environment setup with proper    #
#   compilers and drivers for your target architecture.   #
###########################################################
# Disclaimer: this is meant to give an example of how to  #
#   build a pepper environment, but it is not failproof.  #
###########################################################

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
   #echo Enabling MPI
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
KOKKOS_TAG=4.5.00
KOKKOS_BUILD=Release
KOKKOS_URL=https://github.com/kokkos/kokkos.git

# Enable Sofware Framework (choose one):
# A) Enable CUDA
# KOKKOS_ENABLED=Kokkos_ENABLE_CUDA
# B) Enable HIP
# KOKKOS_ENABLED=Kokkos_ENABLE_HIP
# C) Enable OpenMP
# KOKKOS_ENABLED=Kokkos_ENABLE_OPENMP
# D) Enable threads
KOKKOS_ENABLED=Kokkos_ENABLE_THREADS
# more available on Kokkos website

# Enable Architecture (choose one):
# A) NVidia H100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_HOPPER90
# B) NVidia A100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_AMPERE80
# C) NVidia V100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_VOLTA70
# D) AMD MI250
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_VEGA90A
# E) AMD MI100
# KOKKOS_ARCH_FLAG=Kokkos_ARCH_VEGA908
# F) Intel Skylake
#KOKKOS_ARCH_FLAG=Kokkos_ARCH_SKX
# G) Mac
KOKKOS_ARCH_FLAG=DKokkos_ARCH_ARMV80
# more available on Kokkos website

# Some need extra flags needed for some software frameworks
NO_EXTRA_FLAGS=
CUDA_EXTRA_FLAGS="-DKokkos_ENABLE_CUDA_LAMBDA=On \
                  -DKokkos_ENABLE_CUDA_CONSTEXPR=On"
HIP_EXTRA_FLAGS="-DCMAKE_CXX_COMPILER=$CXX \
                 -DCMAKE_CXX_FLAGS=\"--gcc-toolchain=/soft/compilers/gcc/12.2.0/x86_64-suse-linux\""
# Set this to HIP_EXTRA_FLAGS or CUDA_EXTRA_FLAGS 
#   or NO_EXTRA_FLAGS depending on your build
EXTRA_FLAGS=$NO_EXTRA_FLAGS

# select packages to install (!= 0 to enable)
INSTALL_FORM=1
INSTALL_HDF5=1
INSTALL_LHAPDF=1

# HDF5 Related settings
HDF5_VERSION=1_14_2

# FORM Related settings
FORM_VERSION=v4.3.1

# PEPPER Related settings
PEPPER_VERSION=main

# sometimes autoconf is not available so try installing it
INSTALL_AUTOCONF=0
if ! which autoconf > /dev/null && ([ "$INSTALL_LHAPDF" -ne 0 ] || [ "$INSTALL_HDF5" -ne 0 ] || [ "$INSTALL_FORM" -ne 0 ]); then
   INSTALL_AUTOCONF=1
fi
AUTOCONF_VERSION=2.71

# install in provided path or in current path
export TARGET_DIR=$1
if [ "$#" -ne 1 ]; then
   export TARGET_DIR=$(pwd -LP)
fi

# Alternative: Simple table format
show_simple_summary() {
    echo ""
    echo "Installation Summary:"
    echo "============================================================"    
    echo "Target Directory:      $TARGET_DIR"
    echo "Kokkos Architecture:   $KOKKOS_ARCH_FLAG"
    echo "Build Type:            $KOKKOS_ENABLED"
    echo "MPI Enabled:           $([ "$MPI_ENABLED" = "1" ] && echo "Yes" || echo "No")"
    echo "Install Form:          $([ "$INSTALL_FORM" = "1" ] && echo "Yes" || echo "No")"
    echo "Install Hdf5:          $([ "$INSTALL_HDF5" = "1" ] && echo "Yes" || echo "No")"
    echo "Install LHAPDF:        $([ "$INSTALL_LHAPDF" = "1" ] && echo "Yes" || echo "No")"
    echo ""
}

# Function to get user confirmation
confirm_installation() {
    echo "Do you want to proceed with this configuration? [y/N]"
    read -r response
    case "$response" in
        [yY][eE][sS]|[yY]) 
            return 0
            ;;
        *)
            echo "Installation cancelled."
            exit 1
            ;;
    esac
}

show_simple_summary
confirm_installation

#############################
# installations start here ##
#############################

# make target dir and convert to absolute path
mkdir -p $TARGET_DIR
TARGET_DIR="$(cd "$TARGET_DIR" && pwd -P)"

cd "$TARGET_DIR" || exit 1

export LOGDIR=$TARGET_DIR/build_logs
mkdir -p $LOGDIR



#############################################
## Some helper functions for pretty output ##
#############################################

# Global counter for steps
STEP_COUNTER=0

start_step() {
    local description="$1"
    
    STEP_COUNTER=$((STEP_COUNTER + 1))
    local step_indicator="[$STEP_COUNTER]"
    echo "============================================================"    
    echo "  $step_indicator $description"
    echo -n "  Status: Installing..."
}

check_exit_status() {
    local exit_code=$?
    local description="$1"
    local log_path="$2"
    
    local step_indicator="[$STEP_COUNTER]"
    
    # Clear the "Status: Starting..." line and move up to overwrite the gear line
    printf "\r\033[2K\033[1A\033[2K"
    if [ $exit_code -eq 0 ]; then
        echo "✓ $step_indicator $description"
        echo "  Status: Completed successfully"
	echo "============================================================"    	
        echo
    else
        echo "✗ $step_indicator $description"
        echo "  Status: Failed with exit code $exit_code"
        echo "  Logs: $log_path"
	echo "============================================================"	
        echo
        exit $exit_code
    fi
}

####################
## install Kokkos ##
####################
start_step "Kokkos installation"
(
   set -e
   git clone $KOKKOS_URL -b $KOKKOS_TAG

   cd kokkos   
   cmake -S . -B build \
		     -DCMAKE_INSTALL_PREFIX=local \
		     -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
		     -DCMAKE_CXX_STANDARD=17 \
		     -D$KOKKOS_ARCH_FLAG=ON \
		     -D$KOKKOS_ENABLED=ON \
		     $EXTRA_FLAGS
   
   make -C build -j install

   echo "export KOKKOS_HOME=$PWD/local" > setup.sh
   echo "export CMAKE_PREFIX_PATH=\$KOKKOS_HOME/lib64/cmake/Kokkos:\$CMAKE_PREFIX_PATH" >> setup.sh
   echo "export CPATH=\$KOKKOS_HOME/include:\$CPATH" >> setup.sh
   echo "export PATH=\$KOKKOS_HOME/bin:\$PATH" >> setup.sh
   echo "export LD_LIBRARY_PATH=\$KOKKOS_HOME/lib64:\$LD_LIBRARY_PATH" >> setup.sh
) 1> $LOGDIR/kokkos.stdout.txt 2> $LOGDIR/kokkos.stderr.txt
check_exit_status "Kokkos installation" "$LOGDIR/kokkos..."
source ./kokkos/setup.sh
cd "$TARGET_DIR" || exit 1

#######################
## install Autoconf  ##
#######################
if [ "$INSTALL_AUTOCONF" -ne 0 ]; then
   start_step "AUTOCONF installation"
   (
      set -e
      wget https://ftp.gnu.org/gnu/autoconf/autoconf-$AUTOCONF_VERSION.tar.gz
      tar xf autoconf-$AUTOCONF_VERSION.tar.gz
      cd autoconf-$AUTOCONF_VERSION
      
      ./configure --prefix=$PWD/local
      make -j install
      echo "export AUTOCONF_PATH=$PWD/local" > setup.sh
      echo "export PATH=\$PATH:\$AUTOCONF_PATH/bin" >> setup.sh
   ) 1> $LOGDIR/autoconf.stdout.txt 2> $LOGDIR/autoconf.stderr.txt
   check_exit_status "AUTOCONF installation" "$LOGDIR/autoconf..."
   source autoconf-$AUTOCONF_VERSION/setup.sh
fi

cd "$TARGET_DIR" || exit 1
#######################
## install HDF5      ##
#######################
if [ "$INSTALL_HDF5" -ne 0 ]; then
   start_step "Hdf5 installation"
   (
      set -e
      git clone https://github.com/HDFGroup/hdf5.git -b hdf5-$HDF5_VERSION
      cd hdf5
      if [ "$MPI_ENABLED" -ne 0 ]; then
	  cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$PWD/local -DBUILD_TESTING=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_ENABLE_PARALLEL=ON
      else
	  cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$PWD/local -DBUILD_TESTING=OFF -DHDF5_BUILD_EXAMPLES=OFF
      fi
      make -C build -j install
      
      echo "export HDF5_PATH=$PWD/local" > setup.sh
      echo "export PATH=\$HDF5_PATH/bin:\$PATH" >> setup.sh
      echo "export CMAKE_PREFIX_PATH=\$HDF5_PATH/cmake:\$CMAKE_PREFIX_PATH" >> setup.sh
      echo "export LD_LIBRARY_PATH=\$HDF5_PATH/lib:\$LD_LIBRARY_PATH" >> setup.sh
   ) 1> $LOGDIR/hdf5.stdout.txt 2> $LOGDIR/hdf5.stderr.txt
   check_exit_status "Hdf5 installation" "$LOGDIR/hdf5..."
   source ./hdf5/setup.sh
fi

cd "$TARGET_DIR" || exit 1

#######################
## install LHAPDF    ##
#######################
if [ "$INSTALL_LHAPDF" -ne 0 ]; then
   start_step "LHAPDF installation"
   (
      set -e
      git clone https://gitlab.com/hepcedar/lhapdf.git -b kokkos_version
      cd lhapdf
      
      autoreconf -i --force
      if [ "$MPI_ENABLED" -ne 0 ]; then
         ./configure --prefix=$PWD/local --disable-python --enable-mpi
      else
         ./configure --prefix=$PWD/local --disable-python
      fi
      
      make -j install
      wget https://lhapdfsets.web.cern.ch/current/NNPDF30_nlo_as_0118.tar.gz -O- | tar xz -C $TARGET_DIR/lhapdf/local/share/LHAPDF

      echo "export LHAPDF_PATH=$PWD/local" > setup.sh
      echo "export PKG_CONFIG_PATH=\$PKG_CONFIG_PATH:\$LHAPDF_PATH/lib/pkgconfig" >> setup.sh
   ) 1> $LOGDIR/lhapdf.stdout.txt 2> $LOGDIR/lhapdf.stderr.txt
   check_exit_status "LHAPDF installation" "$LOGDIR/lhapdf..."
   source ./lhapdf/setup.sh
fi

cd "$TARGET_DIR" || exit 1

#######################
## install form      ##
#######################
if [ "$INSTALL_FORM" -ne 0 ]; then
   start_step "form installation"
   (
      git clone https://github.com/vermaseren/form.git -b $FORM_VERSION
      cd form
      autoreconf -i
      ./configure --prefix=$PWD/local CC=$CC CXX=$CXX
      make -j install
      
      echo "export FORM_PATH=$PWD/local" > setup.sh
      echo "export PATH=\$PATH:\$FORM_PATH/bin" >> setup.sh
   ) 1> $LOGDIR/form.stdout.txt 2> $LOGDIR/form.stderr.txt
   check_exit_status "form installation" "$LOGDIR/form..."
   source ./form/setup.sh
fi


cd "$TARGET_DIR" || exit 1

######################
## install Pepper   ##
######################
start_step "Pepper installation"
(
   set -e
   git clone https://gitlab.com/spice-mc/pepper.git -b $PEPPER_VERSION
   cd pepper
   cmake -S . -B build \
		     -DCMAKE_INSTALL_PREFIX=local \
		     -DCMAKE_BUILD_TYPE=$KOKKOS_BUILD \
		     -DCMAKE_CXX_COMPILER=$CXX \
		     $EXTRA_FLAGS
   make -C build -j install
   
   echo "export PEPPER_PATH=$PWD/local" > setup.sh
   echo "export PATH=\$PATH:\$PEPPER_PATH/bin" >> setup.sh
) 1> $LOGDIR/pepper.stdout.txt 2> $LOGDIR/pepper.stderr.txt
check_exit_status "Pepper installation" "$LOGDIR/form..."
source ./pepper/setup.sh

cd "$TARGET_DIR" || exit 1

# Path where setup.sh will be created
OUTPUT_FILE="setup.sh"

# Write the setup script
cat > "$OUTPUT_FILE" << 'EOF'
#!/bin/bash

# Get the directory of this script
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# List of dependency directories
DEPENDENCIES=("form" "hdf5" "kokkos" "lhapdf")

# Source each setup.sh if it exists
for dep in "${DEPENDENCIES[@]}"; do
  SETUP_FILE="$BASE_DIR/$dep/setup.sh"
  if [[ -f "$SETUP_FILE" ]]; then
    echo "Sourcing $dep/setup.sh"
    source "$SETUP_FILE"
  else
    echo "Warning: $dep/setup.sh not found"
  fi
done

echo "Environment setup complete."
EOF

# Make the script executable (optional)
chmod +x "$OUTPUT_FILE"
