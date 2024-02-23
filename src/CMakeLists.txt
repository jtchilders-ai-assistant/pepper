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
  bitmask/bitmask.h
  blockgen_legacy/color.cpp
  blockgen_legacy/color.h
  blockgen_legacy/form_string.h
  citations.cpp
  citations.h
  colour_factor_form_file_generator.cpp
  colour_factor_form_file_generator.h
  colour_factors.cpp
  colour_factors.h
  colour_summer_kernel.h
  colour_summer.cpp
  colour_summer.h
  compiler_warning_macros.h
  cuts.cpp
  cuts.h
  cvec4.h
  debug_writer.h
  debug_writer.cpp
  event_data.h
  event_handle.cpp
  event_handle.h
  event_writer.h
  event_writer.cpp
  external_state_builders.h
  generator.cpp
  generator.h
  flavour_process.h
  flavour_process.cpp
  floating_point_comparisons.h
  helicity.cpp
  helicity.h
  helicity_configurations.cpp
  helicity_configurations.h
  helicity_configurations_kernel.h
  helicity_configurations_mask.cpp
  helicity_configurations_mask.h
  histogram.h
  kernel_macros.h
  kokkos.cpp
  kokkos.h
  massless_rambo_kernel.h
  mass_dresser_kernel.h
  math.h
  math.cpp
  melia_dyck_permutator.cpp
  melia_dyck_permutator.h
  melia_dyck_words.cpp
  melia_dyck_words.h
  mpi.cpp
  mpi.h
  paths.cpp
  paths.h
  pdf_and_alpha_s_kernel.h
  pdf_and_alpha_s.cpp
  pdf_and_alpha_s.h
  permutations.cpp
  permutations.h
  phase_space.cpp
  phase_space.h
  print.cpp
  print.h
  process.cpp
  process.h
  process_kernel.h
  process_integrator.h
  process_integrator.cpp
  rambo.cpp
  rambo.h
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
  settings.cpp
  settings.h
  shuffle_z_direction.h
  sm.h
  sm.cpp
  system.cpp
  system.h
  t_channel_integrator.cpp
  t_channel_integrator.h
  t_channel_kernel.h
  phase_space_manipulator.h
  phase_space_manipulator.cpp
  phase_space_manipulator_kernel.h
  timing.h
  timing.cpp
  progress.h
  progress.cpp
  tree/tree.h
  unweighter.h
  unweighter.cpp
  unweight_kernel.h
  utilities.h
  utilities.cpp
  vec3.h
  vec4.h
  vegas.cpp
  vegas.h
  vegas_kernel.h
  weyl.h
)

find_package(Kokkos)
if (NOT Kokkos_FOUND)
  message(FATAL_ERROR "Cannot find Kokkos (see above for details). The main"
    " versions of Pepper require Kokkos to compile for various CPU and GPU"
    " architectures and make use of their parallel computing power. If you"
    " can't or don't want to provide Kokkos now, you can switch to the"
    " \"native\" version of Pepper (either by switching to the \"native\" git"
    " branch, `git checkout native`, or by downloading one of the \"native\""
    " release tarballs from https://gitlab.com/spice-mc/pepper/-/releases)."
    " The \"native\" versions do not require Kokkos, but can only be compiled"
    " for running on a single CPU thread or on GPU with CUDA support.")
endif()

# Remove system library from Kokkos::LIBDL. This is a hack that was necessary
# to compile on macOS with MacPorts-provided installations of Kokkos and
# clang-17. Otherwise the injected system header search path was used before
# the header search paths for clang-17, such that the wrong C headers were
# found eventually.
get_property(libdl_dirs TARGET Kokkos::LIBDL PROPERTY INTERFACE_INCLUDE_DIRECTORIES)
foreach(dir ${libdl_dirs})
  if(dir MATCHES "/Library/Developer/CommandLineTools/SDKs/.*.sdk/usr/include")
    message(STATUS "`${dir}` is found in the Kokkos-provided header search paths."
      " Will remove to ensure that this does not take precedence over the"
      " standard compiler toolchain header search paths.")
  else()
    list(APPEND new_libdl_dirs "${dir}")
  endif()
endforeach()
set_property(TARGET Kokkos::LIBDL PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${new_libdl_dirs}")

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

target_compile_features(pepperlib PUBLIC ${PEPPER_COMMON_TARGET_COMPILE_FEATURES})
set_target_properties(pepperlib PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})

add_executable(pepper main.cpp)

target_link_libraries(pepper pepperlib)
target_link_libraries(pepper Kokkos::kokkos)
target_link_libraries(pepperlib PUBLIC Kokkos::kokkos)

if (Filesystem_FOUND)
  target_link_libraries(pepper std::filesystem)
endif()

if (HepMC3_FOUND)
  target_link_libraries(pepper ${HEPMC3_LIBRARIES})
endif()

if (MPI_FOUND)
  target_link_libraries(pepper MPI::MPI_CXX)
  target_link_libraries(pepperlib PRIVATE MPI::MPI_CXX)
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
