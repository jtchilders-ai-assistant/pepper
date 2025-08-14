// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/sm.h"

DOCTEST_TEST_CASE("Standard model electron and positron charges")
{
  const auto& smprops = sm_properties::getInstance();
  DOCTEST_CHECK(smprops.hcharge(ELECTRON) == -1);
  DOCTEST_CHECK(smprops.hcharge(-ELECTRON) == 1);
  DOCTEST_CHECK(smprops.hcharge(antiparticle(ELECTRON)) == 1);
}

DOCTEST_TEST_CASE("Standard model top-quark mass modification")
{
  auto& smprops = sm_properties::getInstance();
  const double m {smprops.hmass(TOP_QUARK)};
  smprops.set_mass(TOP_QUARK, 190.0);
  DOCTEST_CHECK(smprops.hmass(TOP_QUARK) == 190.0);
  smprops.set_mass(TOP_QUARK, m);
}
