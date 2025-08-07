list(APPEND CMAKE_MESSAGE_CONTEXT "python_bindings")

set(pybind11_FOUND FALSE)

if (NOT PEPPER_PYTHON_BINDINGS_DISABLED)

  find_package(pybind11 CONFIG)

  if (pybind11_FOUND)
    message(STATUS "This build will include Python bindings (using pybind11).")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  else()
    message(STATUS
      "This build will not include Python bindings (pybind11 not found).")
  endif()

else()

  message(STATUS
    "This build will not include Python bindings (disabled by user).")

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
