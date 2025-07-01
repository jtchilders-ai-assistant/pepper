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
