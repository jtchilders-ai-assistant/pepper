# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Taylor Childers <taylor@jtchilders.com>
# SPDX-FileCopyrightText: © 2025 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

function(SetValueColumnEntry name var)
  if(var)
    set(${name} "ON" PARENT_SCOPE)
  else()
    set(${name} "--" PARENT_SCOPE)
  endif()
endfunction()

function(PrintLine label var)
  SetValueColumnEntry(val "${var}")
  message(STATUS "│ ${label} ${val} │")
endfunction()

if (TARGET manual)
  set(MANUAL_ENABLED TRUE)
endif ()

if (TARGET manpages)
  set(MANPAGES_ENABLED TRUE)
endif ()

message(STATUS "┌────────── SUMMARY ──────────┐")
PrintLine("MPI parallelisation     " "${MPI_FOUND}")
PrintLine("HepMC3/LHEF output      " "${HepMC3_FOUND}")
PrintLine("LHEH5 (HDF5) output     " "${HDF5_FOUND}")
if(HDF5_FOUND)
PrintLine(" HDF5 parallelisation   " "${HDF5_IS_PARALLEL}")
endif()
PrintLine("Internal basic Chili    " 1)
PrintLine("External Chili          " "${Chili_FOUND}")
PrintLine("LHAPDF                  " "${LHAPDF_FOUND}")
if(LHAPDF_FOUND)
PrintLine(" Kokkos support         " "${KOKKOS_LHAPDF_FOUND}")
endif()
PrintLine("Python bindings         " "${pybind11_FOUND}")
PrintLine("Man pages               " "${MANPAGES_ENABLED}")
PrintLine("Manual                  " "${MANUAL_ENABLED}")
message(STATUS "└─────────────────────────────┘")
