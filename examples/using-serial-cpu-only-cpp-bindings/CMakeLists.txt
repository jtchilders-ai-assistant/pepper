# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson <isaacson@fnal.gov>
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.19.0)
project(UsingPepperAsALibrary
  VERSION 1.0.0
  DESCRIPTION "An example that illustrates how to use Pepper as an external library."
)

find_package(Pepper REQUIRED)

add_executable(me2 main_me2.cpp reference_results.h utilities.h)
target_link_libraries(me2 Pepper::pepperlib Kokkos::kokkos)

add_executable(me2_with_fixed_polarisation_vector
  main_me2_with_fixed_polarisation_vector.cpp reference_results.h utilities.h)
target_link_libraries(me2_with_fixed_polarisation_vector
  Pepper::pepperlib Kokkos::kokkos)

add_executable(minimal_me2_with_fixed_polarisation_vector
  minimal_main_me2_with_fixed_polarisation_vector.cpp utilities.h)
target_link_libraries(minimal_me2_with_fixed_polarisation_vector
  Pepper::pepperlib Kokkos::kokkos)

add_executable(me2_from_random_numbers
  main_me2_from_random_numbers.cpp utilities.h)
target_link_libraries(me2_from_random_numbers
  Pepper::pepperlib Kokkos::kokkos)
