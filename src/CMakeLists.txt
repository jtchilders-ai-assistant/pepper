# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Joshua Isaacson
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2025 Carla Lopez
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(pepper PRIVATE main.cpp)

set(PEPPER_LIB_SOURCES
  pepper.cpp
  python_interface.cpp
  argument_parser.cpp
  argument_parser.h
  array_layout.h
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
  current_component.h
  cuts.cpp
  cuts.h
  cvec4.h
  diagnostics.cpp
  diagnostics.h
  debug_writer.cpp
  debug_writer.h
  event_cache_size.cpp
  event_cache_size.h
  event_data.h
  event_handle.cpp
  event_handle.h
  event_reader.cpp
  event_reader.h
  event_table_placement.cpp
  event_table_placement.h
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
  library_interface.cpp
  library_interface.h
  mass_dresser_kernel.h
  massless_rambo_kernel.h
  math.cpp
  math.h
  melia_dyck_permutator.cpp
  melia_dyck_permutator.h
  melia_dyck_words.cpp
  melia_dyck_words.h
  event_pool.cpp
  event_pool.h
  event_store.cpp
  event_store.h
  monte_carlo.cpp
  monte_carlo.h
  nlo/ee3j_insertion.h
  nlo/ee3j_kinematics.h
  nlo/nlo_engine.cpp
  nlo/nlo_engine.h
  nlo/real_phase_space.cpp
  nlo/real_phase_space.h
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
  simd_complex.h
  simd_event_data.h
  simd_vec4.h
  sm.cpp
  sm.h
  system.cpp
  system.h
  signal.cpp
  signal.h
  signal_checker.h
  t_channel_integrator.cpp
  t_channel_integrator.h
  t_channel_kernel.h
  eemumu_channel_kernel.h
  eeee_channel_kernel.h
  timing.cpp
  timing.h
  core/tree.h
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

target_sources(pepperlib PRIVATE ${PEPPER_LIB_SOURCES})

# Cereal is a header-only library. By adding it only to the build interface,
# we can avoid to expose it to consumers of pepperlib.
target_include_directories(pepperlib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cereal>)

# qcdloop-kokkos is header-only; make its headers available to the NLO
# kernels compiled into pepperlib.
target_include_directories(pepperlib PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/qcdloop-kokkos/src/qcdloop)

if (HDF5_FOUND)
  target_sources(lheh5_labels PRIVATE lheh5_labels.cpp)
endif()
