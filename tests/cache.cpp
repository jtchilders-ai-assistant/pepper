#include "tests.h"

#include "src/generator.h"
#include "src/paths.h"

MC_result generate_result(Settings& s)
{
  Generator gen {s, sm};
  gen.optimise();
  if (!s.unweighting_disabled)
    gen.setup_and_optimise_event_unweighting();
  return gen.generate_batches(s.n_batches);
}

// make sure that the event generation result are the same, regardless of
// whether there are cached results available or not
DOCTEST_TEST_CASE("cache test")
{
  Settings s {settings};
  // event output is not needed for the test, instead we check the MC_result of
  // the event generation
  s.event_output_disabled = true;
  // make sure there are some non-zero events
  s.n_batches = 250;
  s.batch_size = 96;
  // make the test as fast, but not entirely trivial
  s.phase_space_settings.optimisation.n_iter = 3;
  s.phase_space_settings.integration.n_iter = 3;

  // run making sure that there is no cache to be read in
  Paths::erase_cache();
  const MC_result result_without_cache {generate_result(s)};

  // run again, this will now use the cache produced previously
  const MC_result result_with_cache {generate_result(s)};

  // make sure there are enough nonzero events available for a meaningful test
  if (result_with_cache.n_nonzero < 10)
    DOCTEST_FAIL("There are not enough non-zero events to test. Increase "
                 "n_batches or batch_size for this test case.");

  DOCTEST_CHECK(result_without_cache.sum ==
                doctest::Approx(result_with_cache.sum));
  DOCTEST_CHECK(result_without_cache.sum2 ==
                doctest::Approx(result_with_cache.sum2));
  DOCTEST_CHECK_EQ(result_without_cache.n_trials, result_with_cache.n_trials);
  DOCTEST_CHECK_EQ(result_without_cache.n_nonzero_after_cuts,
                   result_with_cache.n_nonzero_after_cuts);
  DOCTEST_CHECK_EQ(result_without_cache.n_nonzero, result_with_cache.n_nonzero);
}
