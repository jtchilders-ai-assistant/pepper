if (NOT PEPPER_PYBIND11_DISABLED)

  # expect Pybind11 to be installed
  # can be installed easily in python with:
  #    python -m pip install "pybind11[global]"
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)

  if (pybind11_FOUND)

    message(STATUS "This build will use Pybind11.")

  else()

    message(STATUS "This build will not use Pybind11 (not found).")

  endif()

else()

  message(STATUS "This build will not use Pybind11 (disabled by user).")
  set(pybind11_FOUND FALSE)

endif()
