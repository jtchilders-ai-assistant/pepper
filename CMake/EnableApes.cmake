if (NOT APES_DISABLED)

  find_package(APES)
  link_directories(${APES_LIBDIR})

  if (APES_FOUND)

    message(STATUS "This build will use the Apes phase-space generator support.")

  else()

    message(STATUS
      "This build will not use the Apes phase-space generator (not found).")

  endif()

else()

  message(STATUS "This build will not use Apes support (disabled by user).")

endif()
