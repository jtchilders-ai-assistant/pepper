if (NOT HDF5_DISABLED)

  find_package(HDF5 QUIET COMPONENTS CXX)

  if (HDF5_FOUND)

    message(STATUS "This build will use HDF5 support.")
    add_subdirectory(HighFive EXCLUDE_FROM_ALL)

  else()

    message(STATUS "This build will not use HDF5 (not found).")

  endif()

else()

  message(STATUS "This build will not use HDF5 support (disabled by user).")
  set(HDF5_FOUND 0)

endif()
