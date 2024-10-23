FetchContent_Declare(
  argparse
  GIT_REPOSITORY https://github.com/p-ranav/argparse.git
  GIT_TAG v3.1
  )
FetchContent_MakeAvailable(argparse)
if (NOT BUILD_SHARED_LIBS)
  install(TARGETS argparse EXPORT PepperTargets)
endif()
