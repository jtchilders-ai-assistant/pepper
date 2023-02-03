if (NOT APES_DISABLED)

  find_package(APES QUIET)

  if (APES_FOUND)

    message(STATUS
      "This build will use the Apes phase-space generator support.")
    link_directories(${APES_LIBDIR})

  else()

    message(STATUS
      "This build will not use the Apes phase-space generator (not found).")

  endif()

else()

  message(STATUS "This build will not use Apes support (disabled by user).")
  set(APES_FOUND 0)

endif()
