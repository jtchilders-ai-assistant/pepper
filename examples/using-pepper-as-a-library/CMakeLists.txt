cmake_minimum_required(VERSION 3.17.0)
project(UsingPepperAsALibrary
  VERSION 1.0.0
  DESCRIPTION "An example that illustrates how to use Pepper as an external library."
  )

find_package(Pepper REQUIRED)

add_executable(using_pepper_as_a_library main.cpp)
target_link_libraries(using_pepper_as_a_library Pepper::pepperlib)
