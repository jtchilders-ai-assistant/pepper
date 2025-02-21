cmake_minimum_required(VERSION 3.19.0)
project(UsingPepperAsALibrary
  VERSION 1.0.0
  DESCRIPTION "An example that illustrates how to use Pepper as an external library."
  )

find_package(Pepper REQUIRED)

find_package(Kokkos)
get_filename_component(PEPPER_CMAKE_DIR "${Pepper_CONFIG}" DIRECTORY)
include("${PEPPER_CMAKE_DIR}/Utilities/FixMacPortsKokkos.cmake")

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
