#include "tests.h"

#include "src/sm.h"

DOCTEST_TEST_CASE("Standard model")
{
  const auto& smprops = sm_properties::getInstance();
  DOCTEST_CHECK(smprops.hcharge(ELECTRON) == -1);
  DOCTEST_CHECK(smprops.hcharge(-ELECTRON) == 1);
  DOCTEST_CHECK(smprops.hcharge(antiparticle(ELECTRON)) == 1);
}
