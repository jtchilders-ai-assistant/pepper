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
