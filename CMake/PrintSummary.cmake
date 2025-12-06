# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Define summary table layout
set(PEPPER_SUMMARY_TABLE_HEADER "┌────────────── SUMMARY ──────────────┐")
set(PEPPER_SUMMARY_TABLE_VERTICAL_BORDER "│")
set(PEPPER_SUMMARY_TABLE_FOOTER "└─────────────────────────────────────┘")
# NOTE: Using `string(LENGTH ...` only works with ASCII,
# hence we use a hard-coded value instead.
set(PEPPER_SUMMARY_WIDTH 39)

# Print a summary table line with a label and a value
function(PepperSummaryPrintLine label value)
  string(LENGTH "${label}" label_length)
  string(LENGTH "${value}" var_length)
  math(EXPR padding
    "${PEPPER_SUMMARY_WIDTH} - 4 - ${label_length} - ${var_length}")
  string(REPEAT " " ${padding} spaces)
  message(STATUS
    "${PEPPER_SUMMARY_TABLE_VERTICAL_BORDER} "
    "${label}${spaces}${value}"
    " ${PEPPER_SUMMARY_TABLE_VERTICAL_BORDER}")
endfunction()

# Print a summary table line with a label and a boolean value
function(PrintLineBoolean label var)
  # Parse optional arguments for true and false display values with defaults
  set(true_val "ON")
  set(false_val "--")
  if(ARGC GREATER 2)
    set(true_val "${ARGV2}")
  endif()
  if(ARGC GREATER 3)
    set(false_val "${ARGV3}")
  endif()
  # Set the display value
  if(var)
    set(display_value "${true_val}")
  else()
    set(display_value "${false_val}")
  endif()
  PepperSummaryPrintLine("${label}" "${display_value}")
endfunction()

if (TARGET manual)
  set(MANUAL_ENABLED TRUE)
endif ()

if (TARGET manpages)
  set(MANPAGES_ENABLED TRUE)
endif ()

message(STATUS "${PEPPER_SUMMARY_TABLE_HEADER}")

# Build information
PepperSummaryPrintLine("Build type" "${CMAKE_BUILD_TYPE}")
PrintLineBoolean("Libraries" "${BUILD_SHARED_LIBS}" "Shared" "Static")
PrintLineBoolean("Position-independent code" "${CMAKE_POSITION_INDEPENDENT_CODE}")

# Optional features: general
PrintLineBoolean("MPI parallelisation" "${MPI_FOUND}")
PrintLineBoolean("Python bindings" "${pybind11_FOUND}")
PrintLineBoolean("Man pages" "${MANPAGES_ENABLED}")
PrintLineBoolean("Manual" "${MANUAL_ENABLED}")

# Optional features: physics
PrintLineBoolean("LHAPDF" "${LHAPDF_FOUND}")
if(LHAPDF_FOUND)
  PrintLineBoolean(" Kokkos support" "${KOKKOS_LHAPDF_FOUND}")
endif()
PrintLineBoolean("Internal basic Chili" 1)
PrintLineBoolean("External Chili" "${Chili_FOUND}")

# Optional features: event output
PrintLineBoolean("HepMC3/LHEF output" "${HepMC3_FOUND}")
PrintLineBoolean("LHEH5 (HDF5) output" "${HDF5_FOUND}")
if(HDF5_FOUND)
  PrintLineBoolean(" HDF5 parallelisation" "${HDF5_IS_PARALLEL}")
endif()

message(STATUS "${PEPPER_SUMMARY_TABLE_FOOTER}")
