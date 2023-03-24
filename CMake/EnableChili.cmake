if (NOT CHILI_DISABLED)

    find_package(Chili)

  if (Chili_FOUND)

    message(STATUS
      "This build will use the Chili phase-space generator support.")
    # link_directories(${CHILI_LIBDIR})

  else()

    message(STATUS
      "This build will not use the Chili phase-space generator (not found).")

  endif()

else()

  message(STATUS "This build will not use Chili support (disabled by user).")
  set(Chili_FOUND 0)

endif()
