if (CUDA_FOUND)
  set_source_files_properties(
    main.cpp
    cache.cpp
    matrix_elements.cpp
    PROPERTIES LANGUAGE CUDA)
endif()

set(PEPPER_TEST_SOURCES
  # infrastructure
  main.cpp
  tests.cpp
  tests.h
  doctest.h
  # implementation files containing tests
  cache.cpp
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

add_executable(pepper_test ${PEPPER_TEST_SOURCES})
target_link_libraries(pepper_test pepperlib)

if (Filesystem_FOUND)
  target_link_libraries(pepper_test std::filesystem)
endif()

if (CUDA_FOUND)
  target_link_libraries(pepper_test peppercudalib ${CUDA_curand_LIBRARY})
  if (TARGET Thrust)
    target_link_libraries(pepper_test Thrust)
  else()
    target_include_directories(pepper_test PUBLIC ${THRUST_INCLUDE_DIR})
  endif()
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
set_tests_properties(pepper_test
  PROPERTIES LABELS unit_test
  ENVIRONMENT PEPPER_DATA_PATH=${CMAKE_BINARY_DIR}/data)

# define custom unit-tests target
add_custom_target(unit_test
  COMMAND ${CMAKE_CTEST_COMMAND} -L unit_test
  DEPENDS pepper_test
)
