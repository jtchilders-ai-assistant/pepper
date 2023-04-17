if (NOT HDF5_DISABLED)

  set(HDF5_PREFER_PARALLEL true)
  find_package(HDF5 QUIET)

  if (HDF5_FOUND)

    # turn off everything we can
    set(HIGHFIVE_UNIT_TESTS Off CACHE STRING "Enable unit tests (requires Catch2 to be present)")
    mark_as_advanced(HIGHFIVE_UNIT_TESTS)
    set(HIGHFIVE_EXAMPLES Off)
    set(HIGHFIVE_BUILD_DOCS Off)
    set(HIGHFIVE_USE_BOOST Off)

    add_subdirectory(extern/HighFive EXCLUDE_FROM_ALL)

    message(STATUS "This build will use HDF5 support.")

  else()

    message(STATUS "This build will not use HDF5 (not found).")

  endif()

else()

  message(STATUS "This build will not use HDF5 support (disabled by user).")
  set(HDF5_FOUND 0)

endif()
