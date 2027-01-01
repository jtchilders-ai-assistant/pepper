// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/nlo/dy_real_subtraction.h"

#include <algorithm>
#include <cmath>

namespace {

void check_close(double actual, double expected, double tol = 1.e-12)
{
  DOCTEST_CHECK(std::abs(actual - expected)
                <= tol * std::max({1.0, std::abs(actual), std::abs(expected)}));
}

} // namespace

DOCTEST_TEST_CASE("NLO Drell-Yan real kinematics")
{
  const double s = 1000.0;
  const double x = 0.35;
  const double ct = 0.25;
  const auto p = pepper::nlo::make_dy_real_point(s, x, ct);
  check_close(p.q2, x * s);
  check_close(p.q2, s + p.t + p.u);
  check_close(p.x, p.q2 / s);
  DOCTEST_CHECK(p.t < 0.0);
  DOCTEST_CHECK(p.u < 0.0);
}

DOCTEST_TEST_CASE("NLO Drell-Yan qqbar soft and collinear subtraction")
{
  const double s = 91.1876 * 91.1876;
  const double alpha_s = 0.118;
  double previous_soft = 1.0;
  double previous_coll = 1.0;
  for (double y : {1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7}) {
    const auto soft = pepper::nlo::make_dy_real_point(s, 1.0 - y, 0.3);
    const auto ws = pepper::nlo::dy_qq_real_weights(soft, alpha_s);
    const double rs = std::abs(ws.real - ws.dipole_sum) / ws.real;
    DOCTEST_CHECK(rs < previous_soft);
    previous_soft = rs;

    const double t = -s * y;
    const double u = -s * (1.0 - 0.7) - t;
    const auto coll = pepper::nlo::make_dy_real_point_from_tu(s, t, u);
    const auto wc = pepper::nlo::dy_qq_real_weights(coll, alpha_s);
    const double rc = std::abs(wc.real - wc.dipole_sum) / wc.real;
    DOCTEST_CHECK(rc < previous_coll);
    previous_coll = rc;
  }
  DOCTEST_CHECK(previous_soft < 1.e-10);
  DOCTEST_CHECK(previous_coll < 1.e-7);
}

DOCTEST_TEST_CASE("NLO Drell-Yan qg collinear subtraction")
{
  const double s = 91.1876 * 91.1876;
  const double alpha_s = 0.118;
  double previous = 1.0;
  for (double y : {1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7}) {
    const double u = -s * y;
    const double t = -s * (1.0 - 0.7) - u;
    const auto p = pepper::nlo::make_dy_real_point_from_tu(s, t, u);
    const auto w = pepper::nlo::dy_qg_real_weights(p, alpha_s);
    const double r = std::abs(w.real - w.dipole_sum) / w.real;
    DOCTEST_CHECK(r < previous);
    previous = r;
  }
  DOCTEST_CHECK(previous < 1.e-6);
}

DOCTEST_TEST_CASE("NLO Drell-Yan real matrix elements are positive")
{
  const double s = 1000.0;
  const double alpha_s = 0.118;
  for (double x : {0.1, 0.3, 0.7, 0.95})
    for (double ct : {-0.9, -0.3, 0.2, 0.85}) {
      const auto p = pepper::nlo::make_dy_real_point(s, x, ct);
      const auto qq = pepper::nlo::dy_qq_real_weights(p, alpha_s);
      const auto qg = pepper::nlo::dy_qg_real_weights(p, alpha_s);
      DOCTEST_CHECK(qq.real > 0.0);
      DOCTEST_CHECK(qq.dipole_sum > 0.0);
      DOCTEST_CHECK(qg.real > 0.0);
      DOCTEST_CHECK(qg.dipole_sum > 0.0);
    }
}