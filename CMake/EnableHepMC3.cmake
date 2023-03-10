if (NOT HepMC3_DISABLED)

  find_package(HepMC3 3.02.04 QUIET)

  if (HepMC3_FOUND)

    message(STATUS "This build will use HepMC3.")
    include_directories("${HEPMC3_INCLUDE_DIR}")

  else()

    message(STATUS "This build will not use HepMC3 (not found).")

  endif()

else()

  message(STATUS "This build will not use HepMC3 support (disabled by user).")
  set(HepMC3_FOUND 0)

endif()
