cmake_minimum_required(VERSION 3.17.0)
project(UsingPepperAsALibrary
  VERSION 1.0.0
  DESCRIPTION "An example that illustrates how to use Pepper as an external library."
  )

find_package(Pepper REQUIRED)

find_package(Kokkos)
get_filename_component(PEPPER_CMAKE_DIR "${Pepper_CONFIG}" DIRECTORY)
include("${PEPPER_CMAKE_DIR}/Utilities/FixMacPortsKokkos.cmake")

add_executable(using_pepper_as_a_library main.cpp reference_results.h utilities.h)
target_link_libraries(using_pepper_as_a_library Pepper::pepperlib Kokkos::kokkos)
