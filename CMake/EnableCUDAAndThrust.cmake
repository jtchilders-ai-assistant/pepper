if (NOT DEFINED CUDA_DISABLED)

  find_package(CUDAToolkit)
  set(CUDA_FOUND ${CUDAToolkit_FOUND})
  
  if (CUDA_FOUND)
    message(STATUS "This build will use CUDA support.")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 60)
    endif()
    include(CMake/EnableCUDALanguage.cmake)
    include(CMake/EnableThrust.cmake)
  else()
    message(STATUS "This build will not use CUDA support (not found).")
  endif()

else()

  message(STATUS "This build will not use CUDA support (disabled by user).")

endif()
