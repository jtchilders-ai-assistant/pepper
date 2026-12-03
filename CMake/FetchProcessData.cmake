# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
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
    URL https://zenodo.org/records/24664030/files/pepper_data.tar.gz?download=1
    URL_HASH MD5=1eaf2d54c4a3a7205d36ab0af3d863a9
    DOWNLOAD_DIR "${CMAKE_SOURCE_DIR}/external/downloads"
    DOWNLOAD_NAME pepper_data-3.0.0.tar.gz
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/process_data-3.0.0"
    )
  FetchContent_MakeAvailable(process_data)
  if(POLICY CMP0135)
    cmake_policy(POP)
  endif()
  message(CHECK_PASS "done")
  set(PEPPER_BUILD_PROCDATADIR "${process_data_SOURCE_DIR}")

  # Make sure the archive extracted flat, i.e. that its files ended up directly
  # in PEPPER_BUILD_PROCDATADIR. CMake only strips the leading directory of an
  # archive if that directory is its sole top-level entry, so an archive that
  # carries e.g. macOS AppleDouble metadata ("._" entries) next to it extracts
  # one level too deep. Without this check that goes unnoticed until run time,
  # where it merely looks like every process is missing its color factors.
  if (NOT EXISTS "${PEPPER_BUILD_PROCDATADIR}/2j.csv")
    message(FATAL_ERROR
      "The process data archive did not extract as expected: "
      "\"${PEPPER_BUILD_PROCDATADIR}/2j.csv\" does not exist. The archive "
      "should contain a single top-level directory holding all data files; "
      "note that macOS `tar` adds AppleDouble entries unless it is called "
      "with COPYFILE_DISABLE=1 and --no-mac-metadata.")
  endif()

  # Record the data directory for consumers that need it but cannot know its
  # version, such as the CI test jobs, which run against a build tree that was
  # produced by a separate job.
  file(WRITE "${CMAKE_BINARY_DIR}/process_data_dir.txt"
    "${PEPPER_BUILD_PROCDATADIR}")

  install(
    DIRECTORY "${PEPPER_BUILD_PROCDATADIR}/"
    DESTINATION "${PEPPER_INSTALL_DATADIR}/data"
    MESSAGE_NEVER
    )

else()

  message(STATUS "This build will not make sure process data is available (disabled by user).")
  unset(PEPPER_BUILD_PROCDATADIR)

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
