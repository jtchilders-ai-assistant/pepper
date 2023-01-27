if (CUDA_FOUND)
  set_source_files_properties(
    main.cpp
    PROPERTIES LANGUAGE CUDA)
endif()

add_executable(bg2_test main.cpp doctest.h)
target_link_libraries(bg2_test bg2lib std::filesystem)

if (CUDA_FOUND)
  target_link_libraries(bg2_test bg2cudalib ${CUDA_curand_LIBRARY})
  if (TARGET Thrust)
    target_link_libraries(bg2_test Thrust)
  else()
    target_include_directories(bg2_test PUBLIC ${THRUST_INCLUDE_DIR})
  endif()
endif()

if (HepMC3_FOUND)
  target_link_libraries(bg2_test ${HEPMC3_LIBRARIES})
endif()

if (APES_FOUND)
  target_link_libraries(bg2_test apes Channel Integrator Tools fmt spdlog)
endif()

if (LHAPDF_FOUND)
  target_link_libraries(bg2_test ${LHAPDF_LIBRARIES})
endif()

add_test(NAME bg2_test COMMAND bg2_test)
