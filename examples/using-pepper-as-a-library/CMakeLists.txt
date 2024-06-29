cmake_minimum_required(VERSION 3.17.0)
project(UsingPepperAsALibrary
  VERSION 1.0.0
  DESCRIPTION "An example that illustrates how to use Pepper as an external library."
  )

find_package(Pepper REQUIRED)

find_package(Kokkos)

get_filename_component(PEPPER_CMAKE_DIR "${Pepper_CONFIG}" DIRECTORY)
include("${PEPPER_CMAKE_DIR}/Utilities/FixMacPortsKokkos.cmake")

add_executable(using_pepper_as_a_library main.cpp)
target_link_libraries(using_pepper_as_a_library Pepper::pepperlib Kokkos::kokkos)

add_executable(pepper_with_custom_ran main_custom_ran.cpp)
target_link_libraries(pepper_with_custom_ran Pepper::pepperlib Kokkos::kokkos)
