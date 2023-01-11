if (NOT LHAPDF_DISABLED)

  find_package(PkgConfig REQUIRED)
  pkg_check_modules(LHAPDF REQUIRED IMPORTED_TARGET lhapdf>=6.5)
  link_directories(${LHAPDF_LIBDIR})

  if (LHAPDF_FOUND)

    message(STATUS "This build will use LHAPDF for PDF's.")

  else()

    message(STATUS
      "This build will not use LHAPDF for PDF's (not found).")

  endif()

else()

  message(STATUS "This build will not use LHAPDF for PDS's (disabled by user).")

endif()
