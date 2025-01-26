find_program(RONN_COMMAND NAMES ronn)

if (RONN_COMMAND)

  message(STATUS "This build will generate man files using ronn.")

  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/pepper.1.ronn"
    COMMAND "${RONN_COMMAND}"
    --roff
    --output-dir="${CMAKE_CURRENT_BINARY_DIR}"
    --manual="Pepper v0 Manual"
    --organization="Pepper Collaboration"
    --date="2023-01-21"
    "${CMAKE_CURRENT_SOURCE_DIR}/pepper.1.ronn"
  )

  add_custom_target(
    manpages ALL
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
  )

  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
    DESTINATION ${CMAKE_INSTALL_MANDIR}/man1
  )

else()

  message(STATUS "This build will not generate man files (ronn not found).")

endif()
