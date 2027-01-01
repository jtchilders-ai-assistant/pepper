# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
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
  colour_flows.cpp
  current_component.cpp
  event_cache_size.cpp
  event_generation.cpp
  event_table_placement.cpp
  event_pool.cpp
  math.cpp
  permutations.cpp
  matrix_elements.cpp
  me2_batch.cpp
  nlo_ee3j.cpp
  nlo_real_phase_space.cpp
  nlo_engine.cpp
  nlo_dy_real.cpp
  phase_space_manipulator.cpp
  process.cpp
  progress.cpp
  scale_setter.cpp
  settings.cpp
  sm.cpp
  # helpers
  phase_space_points.h
  )

if (HDF5_FOUND)
  set(PEPPER_TEST_SOURCES ${PEPPER_TEST_SOURCES}
    event_store.cpp
    hdf5_writer.cpp
    labels.cpp
  )
endif()

if (HepMC3_FOUND)
  list(APPEND PEPPER_TEST_SOURCES hepmc3_writer.cpp)
endif()

# The SIMD types use Kokkos SIMD, which is host-only.
if (PEPPER_KOKKOS_HOST_ONLY)
  list(APPEND PEPPER_TEST_SOURCES simd_types.cpp)
endif()
if (PEPPER_SIMD_ENABLED)
  list(APPEND PEPPER_TEST_SOURCES simd_kernels.cpp)
endif()

add_executable(pepper_test ${PEPPER_TEST_SOURCES})
target_link_libraries(pepper_test pepperlib)

if (HDF5_FOUND)
  target_link_libraries(pepper_test lheh5_labels)
  # HighFive is header-only and is linked privately into pepperlib, so the
  # tests that read back HDF5 output need it (and HDF5 itself) in their own
  # right.
  target_link_libraries(pepper_test HighFive::HighFive HDF5::HDF5)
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

if (LHAPDF_FOUND)
  target_link_libraries(pepper_test LHAPDF::lhapdf)
endif()

# Expensive unit tests are assigned to named doctest test suites (see the
# decorators in the test sources); each suite gets its own ctest entry, so
# that `ctest --parallel <n>` can run them concurrently. The fast remainder
# (tests in the default, unnamed suite) runs as the single "fast" entry.
# Each suite entry gets its own working directory, such that concurrently
# running instances do not clash when writing output files. All entries
# carry one of the speed labels "fast", "medium" or "slow".
set(PEPPER_TEST_SUITES
  medium
  diboson_zz_eemm
  diboson_aa_eemm
  diboson_az_eemm
  diboson_zz_eeee
  diboson_aa_eeee
  diboson_az_eeee
  heavy_quark_z
  heavy_quark_a
  heavy_quark_az
  heavy_quark_w
  heavy_quark_mass
  heavy_quark_initial_b
  heavy_quark_channels
)

list(JOIN PEPPER_TEST_SUITES "," PEPPER_TEST_SUITES_JOINED)
add_test(NAME pepper_test_fast
  COMMAND pepper_test --dt-test-suite-exclude=${PEPPER_TEST_SUITES_JOINED})
set_tests_properties(pepper_test_fast PROPERTIES LABELS "unit_test;fast")
set(PEPPER_TEST_NAMES pepper_test_fast)

# The NLO and real-phase-space doctest cases are self-contained: they do not
# invoke FORM or read process data, so they can run in minimal CPU builds.
# Give them a dedicated ctest entry instead of leaving them buried in the
# fast suite, whose other tests require FORM.  This also ensures that a
# BUILD_TESTING=ON build compiles and links every NLO test source.
add_test(NAME pepper_test_nlo
  COMMAND pepper_test "--dt-test-case=*NLO*,massless 3-body phase space:*")
set_tests_properties(pepper_test_nlo PROPERTIES LABELS "unit_test;fast;nlo")
list(APPEND PEPPER_TEST_NAMES pepper_test_nlo)

foreach(suite IN LISTS PEPPER_TEST_SUITES)
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${suite})
  add_test(NAME pepper_test_${suite}
    COMMAND pepper_test --dt-test-suite=${suite}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${suite})
  if (suite STREQUAL "medium")
    set(speed medium)
  else()
    set(speed slow)
  endif()
  set_tests_properties(pepper_test_${suite} PROPERTIES
    LABELS "unit_test;${speed}")
  list(APPEND PEPPER_TEST_NAMES pepper_test_${suite})
endforeach()

# For ctest runs, check only a single phase-space point per process and
# reference dataset; all reference points are checked when the test binary
# is invoked directly (cf. check_points() in matrix_elements.cpp).
set(PEPPER_TEST_ENVIRONMENT "PEPPER_TEST_MAX_POINTS=1")
# On a GPU, evaluating single events is a few hundred times slower than on a
# CPU, and processes with 9 or 10 particles take most of the time. They use the
# same kernels as those with fewer particles, hence skip them.
if (Kokkos_ENABLE_CUDA)
  list(APPEND PEPPER_TEST_ENVIRONMENT "PEPPER_TEST_MAX_PARTICLES=8")
endif()
if (PEPPER_BUILD_PROCDATADIR)
  list(APPEND PEPPER_TEST_ENVIRONMENT
    "PEPPER_DATA_PATH=${PEPPER_BUILD_PROCDATADIR}")
endif()
set_tests_properties(${PEPPER_TEST_NAMES} PROPERTIES
  ENVIRONMENT "${PEPPER_TEST_ENVIRONMENT}")

# define custom unit-tests target
add_custom_target(unit_test
  COMMAND ${CMAKE_CTEST_COMMAND} -L unit_test
  DEPENDS pepper_test
)
