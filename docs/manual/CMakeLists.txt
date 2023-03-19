find_program(JUPYTERBOOK_COMMAND NAMES jupyter-book)
if (JUPYTERBOOK_COMMAND)
  message(STATUS "This build will build the manual using jupyter-book.")

  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  # use dummy OUTPUT, such that the command is always run, since jupyter-book
  # can figure out by itself if it needs to update anything
  add_custom_command(
    OUTPUT "dummy"
    COMMAND "${JUPYTERBOOK_COMMAND}" build
    --path-output="${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )

  add_custom_target(
    manual ALL
    DEPENDS "dummy"
  )

  install(
    DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/_build/html"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  )
endif()
