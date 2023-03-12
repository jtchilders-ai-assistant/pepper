if (NOT HDF5_DISABLED)

  find_package(HDF5 QUIET COMPONENTS CXX)

  if (HDF5_FOUND)

    # TODO: make this optional
    set(HIGHFIVE_USE_BOOST Off)
    add_subdirectory(extern/HighFive)

    message(STATUS "This build will use HDF5 support.")

  else()

    message(STATUS "This build will not use HDF5 (not found).")

  endif()

else()

  message(STATUS "This build will not use HDF5 support (disabled by user).")
  set(HDF5_FOUND 0)

endif()
