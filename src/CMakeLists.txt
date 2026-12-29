# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Joshua Isaacson
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Carla Lopez
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

include(CheckCXXSourceRuns)

check_cxx_source_runs([[
  #include <cmath>
  #include <limits>
  int main() {
    if (!std::numeric_limits<double>::has_infinity)
      return 1;
    double inf = std::numeric_limits<double>::infinity();
    return std::isinf(inf) ? 0 : 1;
  }
]] HAVE_WORKING_STD_INFINITY)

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
  ../include/pepper/pepper.h
  ../include/pepper/python_interface.h
  ../include/pepper/policies.h
  ../include/pepper/process.h
  ../include/pepper/vec4.h
  pepper.cpp
  python_interface.cpp
  argument_parser.cpp
  argument_parser.h
  bitmask/bitmask.h
  blockgen_legacy/color.cpp
  blockgen_legacy/color.h
  blockgen_legacy/form_string.h
  cereal_filesystem.h
  chili_outlier_filter_kernel.h
  chili_outlier_filter.cpp
  chili_outlier_filter.h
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
  diagnostics.cpp
  diagnostics.h
  debug_writer.cpp
  debug_writer.h
  event_data.h
  event_storage.h
  event_handle.cpp
  event_handle.h
  event_reader.cpp
  event_reader.h
  event_writer.cpp
  event_writer.h
  external_state_builders.h
  flavour_process_spec.cpp
  flavour_process_spec.h
  flavour_process.cpp
  flavour_process.h
  floating_point_comparisons.h
  generator.cpp
  generator.h
  helicity_configurations_kernel.h
  helicity_configurations_mask.cpp
  helicity_configurations_mask.h
  helicity_configurations.cpp
  helicity_configurations.h
  helicity.cpp
  helicity.h
  histogram.h
  kernel_macros.h
  kokkos.cpp
  kokkos.h
  mass_dresser_kernel.h
  massless_rambo_kernel.h
  math.cpp
  math.h
  melia_dyck_permutator.cpp
  melia_dyck_permutator.h
  melia_dyck_words.cpp
  melia_dyck_words.h
  monte_carlo.cpp
  monte_carlo.h
  mpi.cpp
  mpi.h
  paths.cpp
  paths.h
  pdf_and_alpha_s_kernel.h
  pdf_and_alpha_s.cpp
  pdf_and_alpha_s.h
  permutations.cpp
  permutations.h
  phase_space_manipulator_kernel.h
  phase_space_manipulator.cpp
  phase_space_manipulator.h
  phase_space.cpp
  phase_space.h
  phase_space_optimiser.cpp
  phase_space_optimiser.h
  policies.cpp
  print.cpp
  print.h
  process_integrator.cpp
  process_integrator.h
  process_kernel.h
  process_survey_data.cpp
  process_survey_data.h
  process.cpp
  process.h
  progress.cpp
  progress.h
  rambo.cpp
  rambo.h
  recursion_kernel.h
  recursion.cpp
  recursion.h
  recursion_plan.cpp
  recursion_plan.h
  rng.cpp
  rng.h
  run_statistics.cpp
  run_statistics.h
  scale_setter_kernel.h
  scale_setter.cpp
  scale_setter.h
  settings_reader.cpp
  settings_reader.h
  settings.cpp
  settings.h
  shuffle_z_direction.h
  sm.cpp
  sm.h
  system.cpp
  system.h
  t_channel_integrator.cpp
  t_channel_integrator.h
  t_channel_kernel.h
  timing.cpp
  timing.h
  tree/tree.h
  unweight_kernel.h
  unweighter.cpp
  unweighter.h
  utilities.cpp
  utilities.h
  vec3.h
  vec4.h
  vegas_kernel.h
  vegas.cpp
  vegas.h
  weyl.h
  sycl_engine/sycl_context.h
  sycl_engine/sycl_context.cpp
  sycl_engine/sycl_buffer.h
  sycl_engine/sycl_aosoa.h
  sycl_engine/sycl_bg_recursion.h
  sycl_engine/sycl_colour_summer.h
  sycl_engine/sycl_pdf_alphas.h
  sycl_engine/sycl_chili_cuts.h
  sycl_engine/sycl_pipeline.h
  sycl_engine/sycl_vegas.h
  sycl_engine/sycl_small_kernels.h
  sycl_engine/sycl_t_channel.h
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
    ../include/pepper/lheh5/utils.h
    ../include/pepper/lheh5/reader.h
    ../include/pepper/lheh5/writer.h
  )
endif()

if (Chili_FOUND)
  set(PEPPER_LIB_SOURCES ${PEPPER_LIB_SOURCES}
    chili_interface.cpp
    chili_interface.h
  )
endif()

add_library(pepperlib ${PEPPER_LIB_SOURCES})

# Expose the LHAPDF device-capability check under a Pepper-owned name so
# source files do not need to consume the legacy Kokkos-named config macro.
target_compile_definitions(pepperlib PUBLIC
  PEPPER_LHAPDF_DEVICE_ENABLED=$<BOOL:${PEPPER_LHAPDF_DEVICE_ENABLED}>)

target_link_libraries(pepperlib PRIVATE argparse)
target_link_libraries(pepperlib PRIVATE rapidfuzz::rapidfuzz)

if (pybind11_FOUND)
  target_link_libraries(pepperlib PRIVATE pybind11::pybind11 Python3::Python)
endif()

if (HepMC3_FOUND)
  target_link_libraries(pepperlib PRIVATE ${HEPMC3_LIBRARIES})
  # `zstr` is a header-only library. By adding it only
  # to the build interface, we can avoid to expose it to consumers of pepperlib,
  # and thus do not need to install it. A consequence is that we need
  # to explicitly link to `zlib` to make sure that consumers link against it.
  target_link_libraries(pepperlib PRIVATE
    $<BUILD_INTERFACE:zstr::zstr> ZLIB::ZLIB)
endif()

target_compile_features(pepperlib PUBLIC ${PEPPER_COMMON_TARGET_COMPILE_FEATURES})
set_target_properties(pepperlib PROPERTIES
  OUTPUT_NAME pepper
  ${PEPPER_COMMON_TARGET_PROPERTIES}
)

# Cereal is a header-only library. By adding it only to the build interface,
# we can avoid to expose it to consumers of pepperlib.
target_include_directories(pepperlib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cereal>)

add_executable(pepper main.cpp)

target_link_libraries(pepper pepperlib)
target_link_libraries(pepper Kokkos::kokkos)
target_link_libraries(pepperlib PRIVATE Kokkos::kokkos)

if (Filesystem_FOUND)
  target_link_libraries(pepper std::filesystem)
endif()

if (HDF5_FOUND)
  add_library(lheh5_labels STATIC ../include/pepper/lheh5/labels.h lheh5_labels.cpp)
  target_link_libraries(pepperlib PRIVATE lheh5_labels)
  # HighFive is a header-only library. By adding it only
  # to the build interface, we can avoid to expose it to consumers of pepperlib,
  # and thus do not need to install it. A consequence is that we need
  # to explicitly link to HDF5 to make sure that consumers link against it.
  target_link_libraries(pepperlib PRIVATE
    $<BUILD_INTERFACE:HighFive::HighFive> HDF5::HDF5)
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

if (HDF5_FOUND)
  install(TARGETS lheh5_labels EXPORT PepperTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
