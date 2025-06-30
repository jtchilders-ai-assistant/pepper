list(APPEND CMAKE_MESSAGE_CONTEXT "argparse")

option(ARGPARSE_INSTALL "Include an install target" Off)
option(ARGPARSE_BUILD_TESTS "Build tests" Off)
option(ARGPARSE_BUILD_SAMPLES "Build samples" Off)
mark_as_advanced(ARGPARSE_INSTALL ARGPARSE_BUILD_TESTS ARGPARSE_BUILD_SAMPLES)

FetchContent_Declare(
  argparse
  GIT_REPOSITORY https://github.com/p-ranav/argparse.git
  GIT_TAG v3.1
  )
FetchContent_MakeAvailable(argparse)
if (NOT BUILD_SHARED_LIBS)
  install(TARGETS argparse EXPORT PepperTargets)
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
