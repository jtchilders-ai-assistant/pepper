#include "config.h"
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

void run_cache_test(const std::string& psi)
{
  Settings s {settings};
  s.phase_space_settings.generator = psi;

  // event output is not needed for the test, instead we check the MC_result of
  // the event generation
  s.event_output_disabled = true;
  // Rambo is not compatible with PDF usage
  if (psi == "Rambo")
    s.pdf_disabled = true;
  // make sure there are some non-zero events (this requires a lot
  // of events since this test uses Rambo)
#if CUDA_FOUND
  s.n_batches = 10;
  s.batch_size = 9216;
#else
  s.n_batches = 1000;
  s.batch_size = 100;
#endif

  // run making sure that there is no cache to be read in
  Paths::erase_cache();
  const MC_result result_without_cache {generate_result(s)};

  // run again, this will now use the cache produced previously
  const MC_result result_with_cache {generate_result(s)};

  // make sure there are enough nonzero events available for a meaningful test
  if (result_with_cache.n_nonzero < 5)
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

// make sure that the event generation result are the same, regardless of
// whether there are cached results available or not (using Rambo)
DOCTEST_TEST_CASE("cache test (Rambo)")
{
  run_cache_test("Rambo");
}

#if Chili_FOUND
// make sure that the event generation result are the same, regardless of
// whether there are cached results available or not (using Chili)
DOCTEST_TEST_CASE("cache test (Chili)")
{
  run_cache_test("Chili");
}
#endif
