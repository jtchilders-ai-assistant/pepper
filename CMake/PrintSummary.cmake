# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Max Knobbe
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

function(pepper_check_boolean var_value result_var)
  # Treat the following values as boolean values (case-insensitive):
  # - TRUE: `1, ON, YES, TRUE, Y`
  # - FALSE: `<undefined>, <empty>`
  # - FALSE: `0, OFF, NO, FALSE, N, IGNORE, NOTFOUND, *-NOTFOUND`
  string(TOUPPER "${var_value}" upper_value)
  if("${upper_value}" STREQUAL "")
    set(${result_var} TRUE PARENT_SCOPE)
  elseif(upper_value MATCHES "^(1|ON|YES|TRUE|Y|0|OFF|NO|FALSE|N|IGNORE|NOTFOUND)$")
    set(${result_var} TRUE PARENT_SCOPE)
  elseif(upper_value MATCHES ".*-NOTFOUND$")
    set(${result_var} TRUE PARENT_SCOPE)
  else()
    set(${result_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# Format and print a configuration summary table.
function(pepper_print_summary_table)
  set(row_specs ${ARGN})
  set(rows "")

  # Transform row_specs to the final rows and find maximum string lengths
  set(max_label_len 0)
  set(max_value_len 0)
  foreach(row_spec ${row_specs})
    string(REPLACE "," ";" row_spec_list "${row_spec}")
    list(LENGTH row_spec_list n_elems)
    list(GET row_spec_list 0 label)
    if (n_elems EQUAL 1)
      # A spec with a single element is treated as a table section row.
      string(TOUPPER "${label}" label)
      list(APPEND rows "${label},")
      continue()
    endif()
    # With at least two values, we treat them as a label/value column entries.
    list(GET row_spec_list 1 value)
    string(STRIP "${value}" value)
    set(row_list "")
    list(APPEND row_list "${label}")
    pepper_check_boolean("${value}" is_boolean)
    if (is_boolean)
      # If the value is a boolean, we display either "ON"/"--" ...
      set(true_val "ON")
      set(false_val "--")
      if (n_elems GREATER_EQUAL 4)
        # ... or, if the spec contains two extra items, we take those.
        list(GET row_spec_list 2 true_val)
        list(GET row_spec_list 3 false_val)
      endif()
      if(value)
        set(value "${true_val}")
      else()
        set(value "${false_val}")
      endif()
      string(STRIP "${value}" value)
    endif()
    list(APPEND row_list "${value}")
    # Now, with the displayed value determined,
    # update the maximum entry lengths.
    string(LENGTH "${label}" label_len)
    if(label_len GREATER max_label_len)
      set(max_label_len ${label_len})
    endif()
    string(LENGTH "${value}" value_len)
    if(value_len GREATER max_value_len)
      set(max_value_len ${value_len})
    endif()
    string(REPLACE ";" "," row_list "${row_list}")
    list(APPEND rows "${row_list}")
  endforeach()

  # Add padding
  math(EXPR col1_width "${max_label_len} + 2")
  math(EXPR col2_width "${max_value_len} + 2")
  math(EXPR total_width "${col1_width} + ${col2_width}")

  # Print table header
  set(table_header " SUMMARY ")
  string(LENGTH "${table_header}" table_header_len)
  math(EXPR total_width_without_title "${total_width} - ${table_header_len}")
  math(EXPR left_separator_width "(${total_width_without_title} + 2 - 1) / 2")
  math(EXPR right_separator_width "${total_width_without_title} / 2")
  string(REPEAT "─" ${left_separator_width} left_separator)
  string(REPEAT "─" ${right_separator_width} right_separator)
  message(STATUS "┌${left_separator}${table_header}${right_separator}┐")

  # Print rows
  foreach(row ${rows})
    string(REPLACE "," ";" row_list "${row}")
    list(GET row_list 0 label)
    list(GET row_list 1 value)
    string(LENGTH "${label}" label_len)
    string(LENGTH "${value}" value_len)
    math(EXPR label_padding "${col1_width} - ${label_len} - 2")
    math(EXPR value_padding "${col2_width} - ${value_len} - 2")
    string(REPEAT " " ${label_padding} label_spaces)
    string(REPEAT " " ${value_padding} value_spaces)
    message(STATUS "│ ${label}${label_spaces}  ${value}${value_spaces} │")
  endforeach()

  # Print table footer
  string(REPEAT "─" ${total_width} separator)
  message(STATUS "└${separator}┘")
endfunction()

# Now, with the generic table printing logic in place,
# we prepare some of the data rows.

# Use the concrete PIC property of the pepperlib target to report whether PIC
# is on or off. We can not use `CMAKE_POSITION_INDEPENDENT_CODE`,
# because its default value is an empty string.
get_property(PEPPERLIB_PIC TARGET pepperlib PROPERTY POSITION_INDEPENDENT_CODE)

if (TARGET manual)
  set(MANUAL_ENABLED TRUE)
endif ()

if (TARGET manpages)
  set(MANPAGES_ENABLED TRUE)
endif ()

# For LHAPDF, we add an optional extra row to report on its Kokkos support.
set(PEPPER_LHAPDF_ROWS " LHAPDF, ${LHAPDF_FOUND}")
if(LHAPDF_FOUND)
  list(APPEND PEPPER_LHAPDF_ROWS "  Kokkos support, ${KOKKOS_LHAPDF_FOUND}")
endif()

# For LHEH5, we add an optional extra row to report
# on the parallelization support of the HDF5 library.
set(PEPPER_LHEH5_ROWS " LHEH5 (HDF5) output, ${HDF5_FOUND}")
if(HDF5_FOUND)
  list(APPEND PEPPER_LHEH5_ROWS "  HDF5 parallelisation, ${HDF5_IS_PARALLEL}")
endif()

# Now use the prepared printing logic and prepared data to print the table.
pepper_print_summary_table(
  "Build information:"
  " Build type, ${CMAKE_BUILD_TYPE}"
  " Libraries, ${BUILD_SHARED_LIBS}, Shared, Static"
  " PIC, ${PEPPERLIB_PIC}"
  " Host LayoutLeft, ${PEPPER_HOST_LAYOUT_LEFT}"
  " Host SIMD (experimental), ${PEPPER_SIMD_ENABLED}"
  " "
  "General features:"
  " MPI parallelisation, ${MPI_FOUND}"
  " Python bindings, ${pybind11_FOUND}"
  " Man pages, ${MANPAGES_ENABLED}"
  " Manual, ${MANUAL_ENABLED}"
  " "
  "Physics features:"
  "${PEPPER_LHAPDF_ROWS}"
  " "
  "Event output:"
  " HepMC3/LHEF output, ${HepMC3_FOUND}"
  "${PEPPER_LHEH5_ROWS}"
)
