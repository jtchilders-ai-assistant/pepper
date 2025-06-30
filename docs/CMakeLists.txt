if (NOT PEPPER_DOCUMENTATION_DISABLED)

  if(NOT PEPPER_MANPAGES_DISABLED)
    add_subdirectory(manpages)
  else()
    message(STATUS "This build will not make manpages (disabled by user).")
  endif()
  if(NOT PEPPER_MANUAL_DISABLED)
    add_subdirectory(manual)
  else()
    message(STATUS "This build will not make the manual (disabled by user).")
  endif()

else()

  message(STATUS "This build will not make any documentation (disabled by user).")

endif()
