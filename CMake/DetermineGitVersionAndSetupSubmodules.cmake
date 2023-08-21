# Adapted from https://cliutils.gitlab.io/modern-cmake/chapters/projects/submodule.html

message(CHECK_START "Finding repository root")
if (EXISTS "${PROJECT_SOURCE_DIR}/.git")
  set(REPO_ROOT_FOUND TRUE)
  message(CHECK_PASS "found (\".git\")")
else()
  message(CHECK_FAIL "not found")
endif()

if (REPO_ROOT_FOUND)
  find_package(Git)
else()
  message(STATUS "Skip finding git (not needed as there is no repository root)")
endif()

# update submodules as needed
if (REPO_ROOT_FOUND AND GIT_FOUND)
  option(GIT_SUBMODULE "Check submodules during build" ON)
  if(GIT_SUBMODULE)
    message(CHECK_START "Updating submodules")
    execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    RESULT_VARIABLE GIT_SUBMOD_RESULT)
    if(GIT_SUBMOD_RESULT EQUAL "0")
      message(CHECK_PASS "done")
    else()
      message(CHECK_FAIL "failed")
      message(FATAL_ERROR "git submodule update --init --recursive failed with ${GIT_SUBMOD_RESULT}, please checkout submodules")
    endif()
  else()
    message(STATUS "Skip updating submodules (GIT_SUBMODULE=OFF)")
  endif()
else()
  message(STATUS "Skip updating submodules (git or repository root not found, see above)")
endif()

set(PACKAGE_GIT_VERSION Unknown)
if (REPO_ROOT_FOUND AND GIT_FOUND)
  message(CHECK_START "Finding package git version")
  # put current git version number into PACKAGE_GIT_VERSION
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE PACKAGE_GIT_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if (NOT ${PACKAGE_GIT_VERSION} EQUAL Unknown)
    message(CHECK_PASS "found (${PACKAGE_GIT_VERSION})")
  else()
    message(CHECK_FAIL "failed")
  endif()
endif()

message(CHECK_START "Checking for packaged external dependencies in \"extern/\"")
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/extern/HighFive/CMakeLists.txt"
    OR NOT EXISTS "${PROJECT_SOURCE_DIR}/extern/argparse/CMakeLists.txt"
    OR NOT EXISTS "${PROJECT_SOURCE_DIR}/extern/mINI/README.md"
    OR NOT EXISTS "${PROJECT_SOURCE_DIR}/extern/vcl/README.md"
    OR NOT EXISTS "${PROJECT_SOURCE_DIR}/extern/zstr/CMakeLists.txt")
  message(CHECK_FAIL "failed")
  message(FATAL_ERROR "The submodules were not all downloaded! GIT_SUBMODULE was turned off or failed. Please update submodules and try again.")
endif()
message(CHECK_PASS "done")
