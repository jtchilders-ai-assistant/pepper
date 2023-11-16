set(LHAPDF_FOUND FALSE)
set(KOKKOS_LHAPDF_FOUND FALSE)

if (NOT LHAPDF_DISABLED)

  find_package(PkgConfig QUIET)

  if (PkgConfig_FOUND)

    pkg_check_modules(LHAPDF IMPORTED_TARGET lhapdf>=6.5)

    if (LHAPDF_FOUND)

      link_directories(${LHAPDF_LIBDIR})

      if (NOT KOKKOS_LHAPDF_DISABLED)
        find_file(CUPDF_H_PATH LHAPDF/CuPDF.h
          PATHS ${LHAPDF_INCLUDE_DIRS} NO_DEFAULT_PATH)
        if(CUPDF_H_PATH)
          set(KOKKOS_LHAPDF_FOUND TRUE)
        endif()
      endif()

      if (KOKKOS_LHAPDF_FOUND)
        message(STATUS "This build will use Kokkos-enabled LHAPDF.")
      else()
        message(STATUS "This build will use LHAPDF.")
      endif()

    else()

      message(STATUS "This build will not use LHAPDF (not found).")

    endif()

  else()

    message(STATUS "This build will not use LHAPDF (PkgConfig not found).")

  endif()


else()

  message(STATUS "This build will not use LHAPDF (disabled by user).")

endif()
