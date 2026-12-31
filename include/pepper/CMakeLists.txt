# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/include/pepper/config.h"
  )
install(FILES "${PROJECT_BINARY_DIR}/include/pepper/config.h"
        DESTINATION include/pepper)

set(PEPPER_LIB_PUBLIC_HEADERS
  pepper.h
  python_interface.h
  policies.h
  process.h
  vec4.h
  initialization_settings.h
)

if (HDF5_FOUND)
  set(PEPPER_LIB_PUBLIC_HEADERS ${PEPPER_LIB_PUBLIC_HEADERS}
    lheh5/labels.h
    lheh5/utils.h
    lheh5/reader.h
    lheh5/writer.h
  )
endif()

target_sources(pepperlib
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
      "${PROJECT_SOURCE_DIR}/include"
    FILES
      ${PEPPER_LIB_PUBLIC_HEADERS}
)

if (HDF5_FOUND)
  target_sources(lheh5_labels
    PUBLIC
      FILE_SET HEADERS
      BASE_DIRS
        "${PROJECT_SOURCE_DIR}/include"
      FILES
        lheh5/labels.h
  )
endif()
