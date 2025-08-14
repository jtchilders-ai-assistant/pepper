// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/config.h"


#include <pepper/vec4.h>
#include "phase_space_points.h"


DOCTEST_TEST_CASE("API Vec4")
{
  const Vec4& p {phase_space_points_n4[0][2]};
  const Pepper::Vec4 public_p {static_cast<Pepper::Vec4>(p)};
  Pepper::Vec4 public_q;
  public_q = public_p;
  for (int i {0}; i < 4; ++i) {
    DOCTEST_CHECK(public_p[i] == public_q[i]);
    DOCTEST_CHECK(public_p[i] == p[i]);
    DOCTEST_CHECK((-public_p)[i] == -p[i]);
  }
}

DOCTEST_TEST_CASE("API CVec4")
{
  const Vec4& p {phase_space_points_n4[0][2]};
  const Vec4& q {phase_space_points_n4[1][2]};
  const Pepper::CVec4 public_c1 {static_cast<Pepper::CVec4>(p + 1.0i * q)};
  Pepper::CVec4 public_c2;
  public_c2 = public_c1;
  for (int i {0}; i < 4; ++i) {
    DOCTEST_CHECK(public_c1[i] == public_c2[i]);
    DOCTEST_CHECK(public_c1[i] == p[i] + 1.0i * q[i]);
    DOCTEST_CHECK((-public_c1)[i] == -p[i] - 1.0i * q[i]);
  }
}
