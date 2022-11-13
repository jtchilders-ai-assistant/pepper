if (NOT CUDA_DISABLED)

  find_package(CUDAToolkit)
  set(CUDA_FOUND ${CUDAToolkit_FOUND})

  if (CUDA_FOUND)

    message(STATUS "This build will use CUDA support.")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 70)
    endif()
    include(CMake/EnableCUDALanguage.cmake)
    include(CMake/EnableThrust.cmake)

    # Enable separable compilation, e.g. to use the "extern" keyword for
    # __constant__ variables.
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

    # Enable experimental relexad constexpr to compile classes that use
    # constexpr operator[] calls to std::array, such as vec4.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -lineinfo")

  else()

    message(STATUS "This build will not use CUDA support (not found).")

  endif()

else()

  message(STATUS "This build will not use CUDA support (disabled by user).")

endif()
