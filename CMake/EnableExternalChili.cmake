list(APPEND CMAKE_MESSAGE_CONTEXT "external_chili")

set(Chili_FOUND 0)
if (PEPPER_Chili_DISABLED)

  message(STATUS "Disable external Chili library support (PEPPER_Chili_DISABLED=TRUE)")

else()

  message(CHECK_START "Finding external Chili library")
  find_package(Chili QUIET)

  if (Chili_FOUND)

    message(CHECK_PASS "found")

  else()

    message(CHECK_FAIL "not found, will build without external Chili support")

  endif()

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
