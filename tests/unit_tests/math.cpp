// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/math.h"

DOCTEST_TEST_CASE("Factorials")
{
  DOCTEST_CHECK(factorial(1) == 1);
  DOCTEST_CHECK(factorial(2) == 2);
  DOCTEST_CHECK(factorial(3) == 6);
  DOCTEST_CHECK(factorial(10) == 3628800);
}

DOCTEST_TEST_CASE("Common mean")
{
  Common_mean_estimator estimator;
  estimator.reserve(2);
  estimator.add_observation(2.0, 0.5);
  estimator.add_observation(3.0, 0.25);
  DOCTEST_CHECK(estimator.mean() == doctest::Approx(2.66666666));
  DOCTEST_CHECK(estimator.stddev() == doctest::Approx(0.408248));
  DOCTEST_CHECK(estimator.dof() == 2);
  DOCTEST_CHECK(estimator.chi2() == doctest::Approx(1.33333333));
  DOCTEST_CHECK(estimator.qvalue() == doctest::Approx(0.513417));
}

DOCTEST_TEST_CASE("Permutations")
{
  std::vector<int> id_perm {0, 1, 2, 3};
  std::vector<int> id_perm_reverted {revert_perm(id_perm)};
  DOCTEST_CHECK(id_perm == id_perm_reverted);

  std::vector<int> perm {0, 2, 3, 1};
  std::vector<int> perm_reverted {revert_perm(perm)};
  DOCTEST_CHECK(perm_reverted == std::vector<int>{0, 3, 1, 2});
}
