/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2025 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include "doctest.h"

#include "src/settings.h"
#include "src/sm.h"

// this global Settings instance can be used by all tests after including
// tests.h; this e.g. allows to set the verbosity from the command
// line and ensure that this is applied throughout all tests
extern Settings settings;
