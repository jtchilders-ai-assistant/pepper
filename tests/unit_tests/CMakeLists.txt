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
  # helpers
  phase_space_points.h
  )

if (VCL_ENABLED)
  set(PEPPER_TEST_SOURCES ${PEPPER_TEST_SOURCES}
    vcl.cpp
  )
endif()

if (HDF5_FOUND)
  set(PEPPER_TEST_SOURCES ${PEPPER_TEST_SOURCES}
    labels.cpp
  )
endif()

add_executable(pepper_test ${PEPPER_TEST_SOURCES})
target_link_libraries(pepper_test PRIVATE pepperlib)

if (HDF5_FOUND)
  target_link_libraries(pepper_test PRIVATE pepper_labels)
endif()


target_link_libraries(pepper_test PUBLIC Kokkos::kokkos)

if (Filesystem_FOUND)
  target_link_libraries(pepper_test PUBLIC std::filesystem)
endif()

if (HepMC3_FOUND)
  target_link_libraries(pepper_test PUBLIC ${HEPMC3_LIBRARIES})
endif()

if (MPI_FOUND)
  target_link_libraries(pepper_test PUBLIC MPI::MPI_CXX)
endif()

if (Chili_FOUND)
  target_link_libraries(pepper_test PUBLIC Chili::Chili)
endif()

if (LHAPDF_FOUND)
  target_link_libraries(pepper_test PUBLIC LHAPDF::lhapdf)
endif()

add_test(NAME pepper_test COMMAND pepper_test)
set_tests_properties(pepper_test
  PROPERTIES LABELS unit_test
  ENVIRONMENT PEPPER_DATA_PATH=${CMAKE_BINARY_DIR}/data)

# define custom unit-tests target
add_custom_target(unit_test
  COMMAND ${CMAKE_CTEST_COMMAND} -L unit_test
  DEPENDS pepper_test
)
