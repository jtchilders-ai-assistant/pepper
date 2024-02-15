set(PEPPER_COMMON_TARGET_COMPILE_FEATURES
  cxx_std_17
)

set(PEPPER_COMMON_TARGET_PROPERTIES
  CXX_EXTENSIONS OFF
)

if (PEPPER_CLANG_TIDY_ENABLED)
  set(PEPPER_COMMON_TARGET_PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES}
    CXX_CLANG_TIDY "${CLANG_TIDY_COMMAND}"
  )
endif()

set(PEPPER_LIB_SOURCES
  citations.cpp
  citations.h
  compiler_warning_macros.h
  host_event_data.h
  event_data.cpp
  event_data.h
  event_writer.h
  event_writer.cpp
  debug_writer.h
  debug_writer.cpp
  settings.h
  settings.cpp
  system.h
  system.cpp
  generator.cpp
  generator.h
  mpi.cpp
  mpi.h
  paths.cpp
  paths.h
  flavour_process.h
  flavour_process.cpp
  histogram.h
  process.h
  process.cpp
  process_kernel.h
  process_integrator.h
  process_integrator.cpp
  cuda_utilities.h
  cuda_utilities.cpp
  utilities.h
  utilities.cpp
  math.h
  math.cpp
  shuffle_z_direction.h
  sm.h
  sm.cpp
  colour_summer.cpp
  colour_summer.h
  colour_summer_kernel.h
  colour_factors.cpp
  colour_factors.h
  colour_factor_form_file_generator.cpp
  colour_factor_form_file_generator.h
  blockgen_legacy/color.cpp
  blockgen_legacy/color.h
  blockgen_legacy/form_string.h
  kernel_macros.h
  print.cpp
  print.h
  permutations.cpp
  permutations.h
  melia_dyck_permutator.cpp
  melia_dyck_permutator.h
  melia_dyck_words.cpp
  melia_dyck_words.h
  phase_space.cpp
  phase_space.h
  rambo.cpp
  rambo.h
  massless_rambo_kernel.h
  t_channel_integrator.cpp
  t_channel_integrator.h
  t_channel_kernel.h
  mass_dresser_kernel.h
  pdf_and_alpha_s.cpp
  pdf_and_alpha_s.h
  pdf_and_alpha_s_kernel.h
  cuts.cpp
  cuts.h
  helicity.cpp
  helicity.h
  helicity_configurations.cpp
  helicity_configurations.h
  helicity_configurations_kernel.h
  helicity_configurations_mask.cpp
  helicity_configurations_mask.h
  external_state_builders.h
  vec3.h
  vec4.h
  cvec4.h
  cvec4.cpp
  weyl.h
  weyl.cpp
  recursion.h
  recursion.cpp
  recursion_kernel.h
  rng.cpp
  rng.h
  run_statistics.cpp
  run_statistics.h
  scale_setter.h
  scale_setter.cpp
  scale_setter_kernel.h
  phase_space_manipulator.h
  phase_space_manipulator.cpp
  phase_space_manipulator_kernel.h
  timing.h
  timing.cpp
  progress.h
  progress.cpp
  tree/tree.h
  floating_point_comparisons.h
  vegas.cpp
  vegas.h
  unweighter.h
  unweighter.cpp
  unweight_kernel.h
  bitmask/bitmask.h
)

if (HepMC3_FOUND)
  set(PEPPER_LIB_SOURCES ${PEPPER_LIB_SOURCES}
    hepmc3_writer.h
    hepmc3_writer.cpp
    lhef_writer.h
    lhef_writer.cpp
  )
endif()

if (HDF5_FOUND)
  set(PEPPER_LIB_SOURCES ${PEPPER_LIB_SOURCES}
    hdf5_writer.cpp
    hdf5_writer.h
    hdf5_phase_space_reader.cpp
    hdf5_phase_space_reader.h
  )
endif()

if (Chili_FOUND)
  set(PEPPER_LIB_SOURCES ${PEPPER_LIB_SOURCES}
    chili_interface.cpp
    chili_interface.h
  )
endif()

if (VCL_ENABLED)
  set(PEPPER_LIB_SOURCES ${PEPPER_LIB_SOURCES}
    vcl_vec4.h
    vcl_vec4.cpp
  )
endif()

add_library(pepperlib ${PEPPER_LIB_SOURCES})

target_link_libraries(pepperlib PRIVATE argparse)

if (HepMC3_FOUND)
  target_link_libraries(pepperlib PRIVATE zstr::zstr)
endif()

if (HDF5_FOUND)
  target_link_libraries(pepperlib PRIVATE HighFive)
endif()

if (CUDA_FOUND)
  set_source_files_properties(
    colour_factors.cpp
    colour_summer.cpp
    cuda_utilities.cpp
    cuts.cpp
    cvec4.cpp
    helicity_configurations.cpp
    main.cpp
    process.cpp
    rambo.cpp
    recursion.cpp
    rng.cpp
    scale_setter.cpp
    unweighter.cpp
    weyl.cpp
    t_channel_integrator.cpp
    pdf_and_alpha_s.cpp
    phase_space_manipulator.cpp
    vegas.cpp
    PROPERTIES LANGUAGE CUDA)
  # The following is a workaround. Currently, we need to compile generator.cpp
  # with the host compiler. But since it includes Thrust headers (via rng.h),
  # which include pragmas unknown to the host compiler, an unknown pragma
  # warning is issued (at least by GCC). Usually, we would anyway suppress
  # common warnings from Thrust headers, but suppressing the "unknown-pragmas"
  # warnings does not work on some compilers (namely, GCC v12 or below). So, we
  # disable it via command line instead, for this source file only.
  set_source_files_properties(
    generator.cpp
    PROPERTIES COMPILE_FLAGS "-Wno-unknown-pragmas")
endif()

target_compile_features(pepperlib PUBLIC ${PEPPER_COMMON_TARGET_COMPILE_FEATURES})
set_target_properties(pepperlib PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})

add_executable(pepper main.cpp)

target_link_libraries(pepper pepperlib)

if (Filesystem_FOUND)
  target_link_libraries(pepper std::filesystem)
endif()

if (CUDA_FOUND)

  add_library(peppercudalib
    device_colour_factors_data.cu
    device_colour_factors_data.cuh
    device_event_data.cu
    device_event_data.cuh
    event_data.cu
    device_permutations.cu
    device_permutations.cuh
    permutations.cu
    rambo.cu
    rng.cu
    sm.cu
  )

  target_link_libraries(pepper peppercudalib ${CUDA_curand_LIBRARY})

  if (TARGET Thrust)
    # use modern method to add the include directory for Thrust
    target_link_libraries(pepperlib PRIVATE Thrust)
    target_link_libraries(peppercudalib Thrust)
    target_link_libraries(pepper Thrust)
  else()
    # fall back to legacy method to add the include directory for Thrust
    target_include_directories(pepperlib PUBLIC ${THRUST_INCLUDE_DIR})
    target_include_directories(peppercudalib PUBLIC ${THRUST_INCLUDE_DIR})
    target_include_directories(pepper PUBLIC ${THRUST_INCLUDE_DIR})
  endif()

  target_compile_features(peppercudalib PUBLIC ${PEPPER_COMMON_TARGET_COMPILE_FEATURES})
  set_target_properties(peppercudalib PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})

endif()

if (HepMC3_FOUND)
  target_link_libraries(pepper ${HEPMC3_LIBRARIES})
endif()

if (MPI_FOUND)
  target_link_libraries(pepper MPI::MPI_CXX)
  target_link_libraries(pepperlib PRIVATE MPI::MPI_CXX)
  if (CUDA_FOUND)
    target_link_libraries(peppercudalib MPI::MPI_CXX)
  endif()
endif()

if (Chili_FOUND)
  target_link_libraries(pepper Chili::Chili)
  target_link_libraries(pepperlib PRIVATE Chili::Chili)
endif()

if (LHAPDF_FOUND)
  target_link_libraries(pepper LHAPDF::lhapdf)
  target_link_libraries(pepperlib PRIVATE LHAPDF::lhapdf)
endif()

target_compile_features(pepper PRIVATE ${PEPPER_COMMON_TARGET_COMPILE_FEATURES})
set_target_properties(pepper PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})

install(TARGETS pepper DESTINATION bin)
install(TARGETS pepperlib EXPORT PepperTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# TODO: Define a proper set of public headers that do not expose any internal
# functionality.
install(FILES generator.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pepper)
