if (NOT PEPPER_PYTHON_BINDINGS_DISABLED)

  # Make the find_package call optional by removing REQUIRED
  find_package(pybind11 CONFIG)

  if (pybind11_FOUND)
    message(STATUS "This build will use Pybind11.")
  else()
    message(WARNING "Pybind11 not found. Continuing without Pybind11.")
    set(pybind11_FOUND FALSE)
  endif()

else()

  message(STATUS "This build will not use Pybind11 (disabled by user).")
  set(pybind11_FOUND FALSE)

endif()
