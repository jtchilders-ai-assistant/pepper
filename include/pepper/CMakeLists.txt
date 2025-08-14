# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

install(FILES
  helicity_treatment.h
  pepper.h
  policies.h
  process.h
  vec4.h
  initialization_settings.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pepper)

if (HDF5_FOUND)
  install(FILES
    lheh5/labels.h
    lheh5/utils.h
    lheh5/reader.h
    lheh5/writer.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pepper/lheh5)
endif()

set(PEPPER_INSTALL_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}")
configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/include/pepper/config.h"
  )
install(FILES "${PROJECT_BINARY_DIR}/include/pepper/config.h"
        DESTINATION include/pepper)
