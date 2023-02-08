if (NOT LHAPDF_DISABLED)

  find_package(PkgConfig QUIET)

  if (PkgConfig_FOUND)

    pkg_check_modules(LHAPDF IMPORTED_TARGET lhapdf>=6.5)

    if (LHAPDF_FOUND)

      message(STATUS "This build will use LHAPDF.")
      link_directories(${LHAPDF_LIBDIR})

    else()

      message(STATUS "This build will not use LHAPDF (not found).")

    endif()

  else()

    message(STATUS "This build will not use LHAPDF (PkgConfig not found).")

  endif()


else()

  message(STATUS "This build will not use LHAPDF (disabled by user).")
  set(LHAPDF_FOUND 0)

endif()
