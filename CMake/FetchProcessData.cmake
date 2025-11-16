# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "data")

if (PEPPER_DATA_FETCHING_ENABLED)

  message(CHECK_START "Making sure process data is available (download and extract if necessary)")
  if(POLICY CMP0135)
    cmake_policy(PUSH)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(
    process_data
    URL        https://zenodo.org/records/17543344/files/pepper_data.tar.gz?download=1
    URL_HASH   MD5=3b9953b4095fb69279eb2ebb4d54b083
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/process_data"
    )
  FetchContent_MakeAvailable(process_data)
  if(POLICY CMP0135)
    cmake_policy(POP)
  endif()
  message(CHECK_PASS "done")
  set(PEPPER_BUILD_PROCDATADIR "${CMAKE_SOURCE_DIR}/external/process_data/")
  install(
    DIRECTORY "${PEPPER_BUILD_PROCDATADIR}"
    DESTINATION "${PEPPER_INSTALL_DATADIR}/data"
    MESSAGE_NEVER
    )

else()

  message(STATUS "This build will not make sure process data is available (disabled by user).")
  unset(PEPPER_BUILD_PROCDATADIR)

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
