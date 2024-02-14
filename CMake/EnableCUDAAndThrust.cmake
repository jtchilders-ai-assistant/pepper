set(CUDA_FOUND 0)
if(PEPPER_CUDA_DISABLED)

  message(STATUS "Disable CUDA support (PEPPER_CUDA_DISABLED=TRUE)")

else()

  message(CHECK_START "Finding the CUDA Toolkit")
  list(APPEND CMAKE_MESSAGE_INDENT "  ")
  find_package(CUDAToolkit)
  set(CUDA_FOUND ${CUDAToolkit_FOUND})
  list(POP_BACK CMAKE_MESSAGE_INDENT)

  if(CUDA_FOUND)

    message(CHECK_PASS "found")

    # enable CUDA as a language
    message(CHECK_START "Enabling the CUDA language")
    list(APPEND CMAKE_MESSAGE_INDENT "  ")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 70)
    endif()
    enable_language(CUDA)
    list(POP_BACK CMAKE_MESSAGE_INDENT)
    message(CHECK_PASS "done")

    # Now enable Thrust, first check if a config file is available ...
    message(CHECK_START "Finding Thrust")
    list(APPEND CMAKE_MESSAGE_INDENT "  ")
    find_package(Thrust CONFIG)
    if(Thrust_FOUND)
      thrust_create_target(Thrust)
      list(POP_BACK CMAKE_MESSAGE_INDENT)
      message(CHECK_PASS "found")
      # Now we can use target_link_libraries with "Thrust".
    else()
      # ... otherwise fall back to our "FindThrust.cmake" module file.
      list(POP_BACK CMAKE_MESSAGE_INDENT)
      message(CHECK_FAIL "not found, will try without config mode next")
      message(CHECK_START "Finding Thrust via find-module heuristics")
      list(APPEND CMAKE_MESSAGE_INDENT "  ")
      find_package(Thrust MODULE REQUIRED)
      list(POP_BACK CMAKE_MESSAGE_INDENT)
      message(CHECK_PASS "found with include dir: ${THRUST_INCLUDE_DIR}")
      # Now we can use target_include_directories with "${THRUST_INCLUDE_DIR}".
    endif()

    # Enable separable compilation, e.g. to use the "extern" keyword for
    # __constant__ variables.
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

    # Enable experimental relexad constexpr to compile classes that use
    # constexpr operator[] calls to std::array, such as vec4.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -lineinfo")

  else()

    message(CHECK_FAIL "not found, will build without CUDA support")

  endif()

endif()
