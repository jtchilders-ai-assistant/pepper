set(LHAPDF_FOUND FALSE)
set(CUDA_LHAPDF_FOUND FALSE)

if (NOT LHAPDF_DISABLED)

  # FindLHAPDF will only use LHAPDF_ROOT_DIR, but for consistency we prefer the
  # LHAPDF_ROOT variable
  if (EXISTS LHAPDF_ROOT)
    set (LHAPDF_ROOT_DIR "${LHAPDF_ROOT}")
  endif()
  find_package(LHAPDF 6.5)

  if (LHAPDF_FOUND)

    link_directories(${LHAPDF_LIBDIR})

    if (CUDA_FOUND AND NOT CUDA_LHAPDF_DISABLED)
      find_file(CUPDF_H_PATH LHAPDF/CuPDF.h
        PATHS ${LHAPDF_INCLUDE_DIRS} NO_DEFAULT_PATH)
      if(CUPDF_H_PATH)
        set(CUDA_LHAPDF_FOUND TRUE)
      endif()
    endif()

    if (CUDA_LHAPDF_FOUND)
      message(STATUS "This build will use CUDA-enabled LHAPDF.")
    else()
      message(STATUS "This build will use LHAPDF.")
    endif()

  else()

    message(STATUS "This build will not use LHAPDF (not found).")

  endif()

else()

  message(STATUS "This build will not use LHAPDF (disabled by user).")

endif()
