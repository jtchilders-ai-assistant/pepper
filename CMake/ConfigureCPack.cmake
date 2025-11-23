# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

string(TOLOWER "${PROJECT_NAME}" CPACK_PACKAGE_NAME)
set(CPACK_PACKAGE_VENDOR "The Pepper Collaboration")
set(CPACK_PACKAGE_DESCRIPTION
  "Pepper (Portable Engine for the Production of Parton-level Event Records) "
  "is an efficient parton-level event generator "
  "to simulate high-energy physics at colliders "
  "such as the Large Hadron Collider (LHC). "
  "It is scalable from a laptop "
  "to large High Performance Computing (HPC) clusters."
)
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${CMAKE_SOURCE_DIR}/README.md")
set(CPACK_VERBATIM_VARIABLES TRUE)
set(CPACK_SOURCE_GENERATOR "TGZ")
set(CPACK_SOURCE_PACKAGE_FILE_NAME
  "${CPACK_PACKAGE_NAME}-${PROJECT_VERSION}")
set(CPACK_SOURCE_IGNORE_FILES
    /\\.git/
    /\\.gitlab-ci.yml
    /\\.gitlab/
    /\\.gitignore
    /\\.mailmap
    /\\.projections.json
    /\\.reuse/
    /build.*/
    /install.*/
    /justfile
    /\\.cache/
    /compile_commands\\.json
    /Session.vim
    /\\.DS_Store
)
if (PEPPER_STANDALONE_SOURCE_PACKAGE_ENABLED)
  set(CPACK_SOURCE_PACKAGE_FILE_NAME
    "${CPACK_SOURCE_PACKAGE_FILE_NAME}-standalone")
else()
  list(APPEND CPACK_SOURCE_IGNORE_FILES "/external/")
endif()
include(CPack)
