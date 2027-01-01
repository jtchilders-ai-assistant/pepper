// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/nlo/ee3j_insertion.h"
#include "src/nlo/ee3j_kinematics.h"

#include <algorithm>
#include <cmath>

using pepper::nlo::EE3J_point;
using pepper::nlo::Insertion_laurent;

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double c_f = 4.0 / 3.0;
constexpr double c_a = 3.0;

void check_close(double actual, double expected, double tol = 1.e-12)
{
  DOCTEST_CHECK(std::abs(actual - expected)
                <= tol * std::max({1.0, std::abs(actual), std::abs(expected)}));
}

void check_laurent(const Insertion_laurent& actual,
                   const Insertion_laurent& expected, double tol = 1.e-12)
{
  check_close(actual.c0, expected.c0, tol);
  check_close(actual.c1, expected.c1, tol);
  check_close(actual.c2, expected.c2, tol);
}
} // namespace

DOCTEST_TEST_CASE("NLO ee3j exact massless kinematics")
{
  const double s = 1000.0;
  const double y12 = 0.2;
  const double y13 = 0.3;
  const double y23 = 0.5;
  const EE3J_point point = pepper::nlo::make_ee3j_point(s, y12, y13, y23);
  const pepper::nlo::Kinematics_check check =
      pepper::nlo::check_ee3j_point(point);

  DOCTEST_CHECK(check.ok);
  check_close(check.s, s);
  check_close(check.y12, y12);
  check_close(check.y13, y13);
  check_close(check.y23, y23);
  check_close(check.y_sum_error, 0.0);
  DOCTEST_CHECK(check.max_mass2_error < 1.e-14);
  DOCTEST_CHECK(check.max_momentum_error < 1.e-14);
}

DOCTEST_TEST_CASE("NLO ee3j kinematics reject unphysical points")
{
  EE3J_point point = pepper::nlo::make_ee3j_point(100.0, 0.2, 0.3, 0.5);
  point.p[4].e += 1.0;
  DOCTEST_CHECK_FALSE(pepper::nlo::check_ee3j_point(point).ok);

  point = pepper::nlo::make_ee3j_point(100.0, 0.2, 0.3, 0.5);
  point.p[3].x += 0.1;
  DOCTEST_CHECK_FALSE(pepper::nlo::check_ee3j_point(point).ok);
}

DOCTEST_TEST_CASE("NLO qqbar Catani-Seymour insertion")
{
  const double s = 91.1876 * 91.1876;
  const Insertion_laurent at_s =
      pepper::nlo::cs_i_qqbar(s, std::sqrt(s));
  check_laurent(at_s,
                {c_f * (10.0 - pi * pi), 3.0 * c_f, 2.0 * c_f});

  // Explicit (mu_r^2/s)^epsilon expansion at a different scale.
  const double mu_r = 0.5 * std::sqrt(s);
  const double log_mu2_s = std::log(mu_r * mu_r / s);
  const Insertion_laurent shifted = pepper::nlo::cs_i_qqbar(s, mu_r);
  check_laurent(shifted,
                {at_s.c0 + at_s.c1 * log_mu2_s
                     + 0.5 * at_s.c2 * log_mu2_s * log_mu2_s,
                 at_s.c1 + at_s.c2 * log_mu2_s, at_s.c2});
}

DOCTEST_TEST_CASE("NLO ee3j insertion colour sum and poles")
{
  const int nf = 5;
  const double beta0 = 23.0 / 3.0;
  const double y = 1.0 / 3.0;
  const double s = 200.0 * 200.0;
  const Insertion_laurent insertion =
      pepper::nlo::cs_i_ee3j_raw(y, y, y, s, std::sqrt(s), nf);

  check_close(pepper::nlo::ee3j_sum_colour_charges(), 2.0 * c_f + c_a);
  check_close(insertion.c2, 2.0 * c_f + c_a);
  check_close(insertion.c1,
              3.0 * c_f + 0.5 * beta0
                  + (2.0 * c_f + c_a) * std::log(3.0));
  DOCTEST_CHECK(std::isfinite(insertion.c0));
}

DOCTEST_TEST_CASE("NLO ee3j insertion scale logarithms")
{
  const double y12 = 0.2;
  const double y13 = 0.3;
  const double y23 = 0.5;
  const double s = 1000.0;
  const int nf = 5;
  const Insertion_laurent i1 =
      pepper::nlo::cs_i_ee3j_raw(y12, y13, y23, s, std::sqrt(s), nf);
  const Insertion_laurent i2 =
      pepper::nlo::cs_i_ee3j_raw(y12, y13, y23, s,
                                 2.0 * std::sqrt(s), nf);

  check_close(i2.c2, i1.c2);
  check_close(i2.c1 - i1.c1,
              2.0 * (2.0 * c_f + c_a) * std::log(2.0));

  // The factored form must reproduce the raw coefficients after restoring
  // the common (mu_r^2/s)^epsilon factor.
  const Insertion_laurent factored = pepper::nlo::cs_i_ee3j_factored(
      y12, y13, y23, s, 2.0 * std::sqrt(s), nf);
  const double l = std::log(4.0);
  check_close(i2.c2, factored.c2);
  check_close(i2.c1, factored.c1 + factored.c2 * l);
  check_close(i2.c0,
              factored.c0 + factored.c1 * l + 0.5 * factored.c2 * l * l);
}

DOCTEST_TEST_CASE("NLO ee3j insertion universal poles and scale covariance sweep")
{
  // Deterministic physical phase-space points (y12+y13+y23=1).  These
  // checks are independent of any particular virtual-amplitude model: the
  // Catani-Seymour insertion must have the universal double pole
  // 2*C_F+C_A and the exact MS-bar scale shift of the single pole.
  const double s = 200.0 * 200.0;
  const int nf = 5;
  const double y_points[][3] = {
      {0.20, 0.30, 0.50}, {0.10, 0.20, 0.70},
      {0.05, 0.45, 0.50}, {0.34, 0.33, 0.33},
      {0.02, 0.49, 0.49}, {0.49, 0.02, 0.49},
      {0.49, 0.49, 0.02}, {0.15, 0.35, 0.50},
      {0.25, 0.25, 0.50}, {0.12, 0.38, 0.50},
      {0.08, 0.42, 0.50}, {0.30, 0.20, 0.50},
      {0.40, 0.30, 0.30}, {0.05, 0.25, 0.70},
      {0.01, 0.49, 0.50}, {0.22, 0.33, 0.45}};
  for (const auto& y : y_points) {
    const Insertion_laurent i1 =
        pepper::nlo::cs_i_ee3j_raw(y[0], y[1], y[2], s, std::sqrt(s), nf);
    const Insertion_laurent i2 = pepper::nlo::cs_i_ee3j_raw(
        y[0], y[1], y[2], s, 2.0 * std::sqrt(s), nf);
    check_close(i1.c2, 2.0 * c_f + c_a);
    check_close(i2.c2, i1.c2);
    check_close(i2.c1 - i1.c1,
                2.0 * (2.0 * c_f + c_a) * std::log(2.0));
    check_close(i2.c0 - i1.c0,
                2.0 * i1.c1 * std::log(2.0)
                    + 2.0 * (2.0 * c_f + c_a)
                          * std::log(2.0) * std::log(2.0));
    DOCTEST_CHECK(std::isfinite(i1.c0));
  }
}