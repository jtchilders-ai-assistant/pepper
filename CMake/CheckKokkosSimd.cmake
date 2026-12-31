# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Warn if Kokkos is not configured for a CPU architecture with vector
# instructions. Its SIMD types then hold a single number only, such that
# PEPPER_SIMD_ENABLED has no benefit. Kokkos does not export this information
# to CMake, hence read its generated configuration header.

if (PEPPER_KOKKOS_EMBEDDED)
  set(_kokkos_config_dirs "${Kokkos_BINARY_DIR}")
else()
  get_target_property(_kokkos_config_dirs
    Kokkos::kokkoscore INTERFACE_INCLUDE_DIRECTORIES)
endif()
find_file(_kokkos_config_header KokkosCore_config.h
  PATHS ${_kokkos_config_dirs} NO_DEFAULT_PATH NO_CACHE)

if (_kokkos_config_header)
  # these are the macros that Kokkos_SIMD.hpp uses to select its SIMD types
  file(STRINGS "${_kokkos_config_header}" _kokkos_simd_archs
    REGEX "^#define KOKKOS_ARCH_(AVX2|AVX512XEON|ARM_NEON|ARM_SVE)$")
  if (NOT _kokkos_simd_archs)
    message(WARNING
      "PEPPER_SIMD_ENABLED is set, but Kokkos is not configured for a CPU "
      "architecture with supported vector instructions (AVX2, AVX-512, NEON "
      "or SVE). Pepper will therefore not process several events at once. "
      "Configure Kokkos with -DKokkos_ARCH_NATIVE=ON, or with the "
      "Kokkos_ARCH_<CPU> option for the CPU that Pepper will run on.")
  endif()
else()
  message(STATUS
    "Could not check if Kokkos is configured for SIMD: "
    "KokkosCore_config.h not found")
endif()

unset(_kokkos_config_dirs)
unset(_kokkos_config_header)
unset(_kokkos_simd_archs)
