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
