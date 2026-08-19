# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# define and configure system-test driver
set(SHELL /bin/bash)
set(DRIVER ${PROJECT_BINARY_DIR}/tests/system_tests/driver.sh)
configure_file (
  "${PROJECT_SOURCE_DIR}/tests/system_tests/driver.sh.in"
  "${DRIVER}"
  @ONLY
)

# define tests, including reference cross section results
add_test(
  du_du_partonic
  /bin/bash ${DRIVER}
  du_du_partonic 1700.57 1.17144 "")
list(APPEND PEPPER_SYSTEM_TESTS du_du_partonic)
if (LHAPDF_FOUND)
  if (Kokkos_ENABLE_CUDA)
    # increase number of points to accommodate larger batch size with CUDA
    set(PP_JJ_ARGS "--settings phase_space.optimisation.n_nonzero_min=100000,phase_space.integration.n_nonzero_min=500000")
    set(DD_EE_ARGS "--settings phase_space.optimisation.n_nonzero_min=4000,phase_space.integration.n_nonzero_min=20000")
  else()
    set(PP_JJ_ARGS "")
  endif()
  add_test(
    pp_jj
    /bin/bash ${DRIVER}
    pp_jj 1.17672e+08 75031.4 "${PP_JJ_ARGS}")
  list(APPEND PEPPER_SYSTEM_TESTS pp_jj)
  add_test(
    ddbar_ee
    /bin/bash ${DRIVER}
    ddbar_ee 605.143 0.205978 "${DD_EE_ARGS}")
  add_test(
    ddbar_eeg
    /bin/bash ${DRIVER}
    ddbar_eeg 22.6554 0.0166994 "")
  # Zpt2 is a boson-transverse-momentum bias, so it needs a process whose boson
  # actually recoils; at Born level the lepton pair has zero pT and zero bias.
  add_test(
    ddbar_eeg_with_ps_bias
    /bin/bash ${DRIVER}
    ddbar_eeg 22.6554 0.0166994 "--settings phase_space.enhance_function=Zpt2")
  list(APPEND PEPPER_SYSTEM_TESTS ddbar_ee ddbar_eeg ddbar_eeg_with_ps_bias)
endif()

if (HDF5_FOUND)
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/events.hdf5
    ${CMAKE_CURRENT_BINARY_DIR}/events.hdf5
    COPYONLY
  )
  add_test(NAME h5show
           COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/check_h5show.py
           $<TARGET_FILE:pepper-h5show>
  )
  add_test(NAME h5edit
           COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/check_h5edit.py
           $<TARGET_FILE:pepper-h5edit>
  )
  list(APPEND PEPPER_SYSTEM_TESTS h5show h5edit)
endif()

# All system tests are fast except pp_jj, which takes several seconds and
# hence gets the "slow" label, cf. the speed labels defined for the unit
# tests in tests/unit_tests/CMakeLists.txt.
set_tests_properties(${PEPPER_SYSTEM_TESTS} PROPERTIES
  LABELS "system_test;fast")
if (LHAPDF_FOUND)
  set_tests_properties(pp_jj PROPERTIES LABELS "system_test;slow")
endif()

if (PEPPER_BUILD_PROCDATADIR)
  set_tests_properties(${PEPPER_SYSTEM_TESTS} PROPERTIES
    ENVIRONMENT PEPPER_DATA_PATH=${PEPPER_BUILD_PROCDATADIR})
endif()

# define custom system-tests target
add_custom_target(system_test
  COMMAND ${CMAKE_CTEST_COMMAND} -L system_test
  DEPENDS pepper
)
