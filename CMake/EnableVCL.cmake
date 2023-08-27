if (NOT VCL_DISABLED)

  set(VCL_ENABLED FALSE)

  if (CUDA_FOUND)

    message(STATUS "This build will not use vector instructions (CUDA is used instead).")

  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES .*arm.*)

    # NOTE: to use vector instructions on arm architectures, the VCL manual
    # suggests to use the Highway library at https://github.com/google/highway
    message(STATUS "This build will not use vector instructions (not supported for ${CMAKE_SYSTEM_PROCESSOR}).")

  else()

    set(VCL_ENABLED TRUE)
    message(STATUS "This build will use vector instructions.")

  endif()

else()

  message(STATUS "This build will not use VCL support (disabled by user).")
  set(VCL_ENABLED 0)

endif()