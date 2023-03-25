if (CUDA_FOUND)
  set_source_files_properties(
    main.cpp
    cache.cpp
    matrix_elements.cpp
    PROPERTIES LANGUAGE CUDA)
endif()

add_executable(pepper_test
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

if (NOT MPI_DISABLED)
  # The following is a workaround. See:
  # https://gitlab.com/spice-mc/Chili/-/issues/1
  target_compile_definitions(pepper_test PUBLIC ENABLE_MPI)
endif()

if (Chili_FOUND)
  target_link_libraries(pepper_test chili Channel Integrator Tools fmt spdlog)
endif()

if (LHAPDF_FOUND)
  target_link_libraries(pepper_test ${LHAPDF_LIBRARIES})
endif()

add_test(NAME pepper_test COMMAND pepper_test)
