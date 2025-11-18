# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

set(PEPPER_TEST_SOURCES
  # infrastructure
  main.cpp
  tests.cpp
  tests.h
  doctest.h
  # implementation files containing tests
  api.cpp
  cache.cpp
  event_generation.cpp
  math.cpp
  permutations.cpp
  matrix_elements.cpp
  process.cpp
  progress.cpp
  settings.cpp
  sm.cpp
  # helpers
  phase_space_points.h
  )

if (HDF5_FOUND)
  set(PEPPER_TEST_SOURCES ${PEPPER_TEST_SOURCES}
    labels.cpp
  )
endif()

add_executable(pepper_test ${PEPPER_TEST_SOURCES})
target_link_libraries(pepper_test pepperlib)

if (HDF5_FOUND)
  target_link_libraries(pepper_test lheh5_labels)
endif()


target_link_libraries(pepper_test Kokkos::kokkos)

if (Filesystem_FOUND)
  target_link_libraries(pepper_test std::filesystem)
endif()

if (HepMC3_FOUND)
  target_link_libraries(pepper_test ${HEPMC3_LIBRARIES})
endif()

if (MPI_FOUND)
  target_link_libraries(pepper_test MPI::MPI_CXX)
endif()

if (Chili_FOUND)
  target_link_libraries(pepper_test Chili::Chili)
endif()

if (LHAPDF_FOUND)
  target_link_libraries(pepper_test LHAPDF::lhapdf)
endif()

add_test(NAME pepper_test COMMAND pepper_test)
if (PEPPER_BUILD_PROCDATADIR)
  set_tests_properties(pepper_test
    PROPERTIES LABELS unit_test
    ENVIRONMENT PEPPER_DATA_PATH=${PEPPER_BUILD_PROCDATADIR})
endif()

# define custom unit-tests target
add_custom_target(unit_test
  COMMAND ${CMAKE_CTEST_COMMAND} -L unit_test
  DEPENDS pepper_test
)
