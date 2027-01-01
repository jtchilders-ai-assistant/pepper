// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/nlo/nlo_engine.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double c_f = 4.0 / 3.0;

void check_close(double actual, double expected, double tol = 1.e-12)
{
  DOCTEST_CHECK(std::abs(actual - expected)
                <= tol * std::max({1.0, std::abs(actual), std::abs(expected)}));
}
} // namespace

DOCTEST_TEST_CASE("NLO ee2j real-dipole integral")
{
  // The device integrand must be the explicit R-D combination, not a
  // pre-cancelled fit.  Check it against the analytic simplification
  // R-D = -C_F [y/(1-y') + y'/(1-y)] at interior phase-space points.
  for (const auto& point : {std::pair<double, double> {0.2, 0.3},
                            {0.05, 0.4}, {0.3, 0.05}, {0.1, 0.1},
                            {0.45, 0.45}, {1.e-3, 0.2}}) {
    const double y = point.first;
    const double yp = point.second;
    double r = 0.0;
    double d = 0.0;
    pepper::nlo::ee2j_real_and_dipoles(y, yp, r, d);
    check_close(r - d, -c_f * (y / (1.0 - yp) + yp / (1.0 - y)),
                1.e-9);
  }

  // The final-final Catani-Seymour dipoles integrated over the complete
  // massless 3-parton phase space give -B*alpha_s/(3*pi).  This is the
  // analytic result of the same subtracted integral that
  // ee2j_real_correction() evaluates by Gauss-Legendre quadrature.
  for (const double alpha_s : {0.118, 0.2})
    check_close(pepper::nlo::ee2j_real_correction(alpha_s),
                -alpha_s / (3.0 * pi), 1.e-7);
}

DOCTEST_TEST_CASE("NLO ee2j virtual and insertion poles cancel")
{
  for (const auto& point :
       {std::pair<double, double> {91.1876, 0.118},
        std::pair<double, double> {200.0, 0.2}}) {
    const double sqrts = point.first;
    const double alpha_s = point.second;
    const double s = sqrts * sqrts;
    const auto vi = pepper::nlo::evaluate_ee2j_vi(s, sqrts, alpha_s);
    const double pref = alpha_s / (2.0 * pi) * c_f;

    check_close(vi.born, 1.0);
    check_close(vi.v_eps2, -2.0 * pref);
    check_close(vi.i_eps2, 2.0 * pref);
    check_close(vi.v_eps1, -3.0 * pref);
    check_close(vi.i_eps1, 3.0 * pref);
    check_close(vi.v_fin, pref * (pi * pi - 8.0));
    check_close(vi.i_fin, pref * (10.0 - pi * pi));
    check_close(vi.vi_fin, 2.0 * pref);
    DOCTEST_CHECK(vi.rel_pole_err_eps2 < 1.e-12);
    DOCTEST_CHECK(vi.rel_pole_err_eps1 < 1.e-12);
  }
}

DOCTEST_TEST_CASE("NLO ee2j inclusive weight factor")
{
  for (const auto& point :
       {std::pair<double, double> {91.1876, 0.118},
        std::pair<double, double> {200.0, 0.2}}) {
    const double sqrts = point.first;
    const double alpha_s = point.second;
    const double s = sqrts * sqrts;
    const double expected = 1.0 + alpha_s / pi;

    check_close(pepper::nlo::ee2j_weight_factor(s, sqrts, alpha_s, "full"),
                expected, 1.e-7);
    check_close(pepper::nlo::ee2j_weight_factor(s, sqrts, alpha_s, "born"),
                1.0);

    const auto vi = pepper::nlo::evaluate_ee2j_vi(s, sqrts, alpha_s);
    check_close(pepper::nlo::ee2j_weight_factor(s, sqrts, alpha_s, "vi"),
                1.0 + vi.vi_fin);
    check_close(pepper::nlo::ee2j_weight_factor(s, sqrts, alpha_s, "real"),
                1.0 + pepper::nlo::ee2j_real_correction(alpha_s), 1.e-7);
  }
}

DOCTEST_TEST_CASE("NLO settings are disabled by default")
{
  const Settings s;
  DOCTEST_CHECK_FALSE(s.nlo.enabled);
  DOCTEST_CHECK(s.nlo.mode == "full");
  check_close(s.nlo.mu_r_factor, 1.0);
  check_close(s.nlo.mu_f_factor, 1.0);
}