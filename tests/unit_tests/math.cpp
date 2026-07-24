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

DOCTEST_TEST_CASE("Convergence checker")
{
  DOCTEST_SUBCASE("disabled by non-positive threshold or count")
  {
    for (Convergence_checker checker :
         {Convergence_checker {0.0, 3}, Convergence_checker {0.05, 0}}) {
      DOCTEST_CHECK_FALSE(checker.enabled());
      for (int i {0}; i < 10; ++i)
        checker.add_observation(1.0);
      DOCTEST_CHECK_FALSE(checker.has_converged());
    }
  }

  DOCTEST_SUBCASE("converges after n non-improving observations")
  {
    Convergence_checker checker {0.05, 3};
    DOCTEST_CHECK(checker.enabled());
    checker.add_observation(1.0);
    // improvements above the 5% threshold reset the counter
    checker.add_observation(0.5);
    checker.add_observation(0.499);
    checker.add_observation(0.51);
    DOCTEST_CHECK_FALSE(checker.has_converged());
    checker.add_observation(0.498);
    DOCTEST_CHECK(checker.has_converged());
  }

  DOCTEST_SUBCASE("slow improvements accumulate against the reference")
  {
    // each observation improves by 2% with a 5% threshold; since the
    // reference value stays anchored until undercut by more than the
    // threshold, the third observation counts as a significant improvement
    Convergence_checker checker {0.05, 3};
    checker.add_observation(1.0);
    checker.add_observation(0.98);
    checker.add_observation(0.96);
    checker.add_observation(0.94);
    DOCTEST_CHECK_FALSE(checker.has_converged());
  }

  DOCTEST_SUBCASE("non-finite observations do not contribute")
  {
    Convergence_checker checker {0.05, 2};
    checker.add_observation(1.0);
    checker.add_observation(1.0);
    checker.add_observation(NAN);
    checker.add_observation(1.0);
    DOCTEST_CHECK_FALSE(checker.has_converged());
    checker.add_observation(1.0);
    DOCTEST_CHECK(checker.has_converged());
  }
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
