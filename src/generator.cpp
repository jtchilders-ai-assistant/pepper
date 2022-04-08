#include "generator.h"
#include "print.h"
#include "rng.h"
#include "settings.h"

Generator::Generator(const Settings& s)
    : proc {s.process}, perm {proc}, colour_summer {proc.uid(), perm.n(), s},
      evt {proc.n_ptcl(), s.helicity_mode, perm.n(), s.batch_size},
      rambo {proc.n_ptcl(), 14000}, cuts {proc.n_ptcl(), 20.0, 2.5, 0.4},
      hel_conf {s.helicity_mode, s.fixed_helicities, proc.n_ptcl()},
      bg {proc.n_ptcl()}, me2_only {s.me2_only}
{
  init_random_seed();
}

MC_result Generator::generate_batches(int n_batches)
{
  double sum {0.0};
  double sum2 {0.0};

  const int n_perm {perm.n()};
  int n_passed = 0;

  const bool should_precalculate_all_external_states {
      hel_conf.mode() == Helicity_mode::summing ||
      hel_conf.mode() == Helicity_mode::cached_summing};

  for (int b {0}; b < n_batches; ++b) {
    fill_random_numbers(evt);
    rambo.fill_momenta(evt);
    n_passed += cuts.fill(evt);
    if (!me2_only)
      rambo.update_weights(evt);
    colour_summer.reset_me2(evt);

    if (should_precalculate_all_external_states) {
      hel_conf.precalculate_all_external_states(evt, proc);
    }

    for (hel_conf.reset(); hel_conf.advance();) {

      hel_conf.debug_current(evt, 0);

      if (!should_precalculate_all_external_states) {
        hel_conf.precalculate_external_states(evt, proc);
      }

      for (int p {0}; p < n_perm; ++p) {
        bg.prepare(evt, hel_conf, perm, p);
        bg.perform(evt);
        bg.fill_matrix_elements(evt, hel_conf, perm, p);
      }
      evt.debug_me(0);

      colour_summer.update_me2(evt);
    }
    sum += evt.xs_sum();
    sum2 += evt.xs2_sum();
  }

  double prefac {1.0};
  prefac *= proc.averaging_factor(hel_conf);
  prefac *= proc.coupling_factor();
  prefac *= proc.final_state_symmetry_factor();
  if (!me2_only) {
    prefac *= rambo.flux_factor();
    prefac *= 3.89379656e8; // conversion from natural units to GeV
  }

  const int n_events {n_batches * evt.batch_size()};

  MC_result result;
  result.mean = prefac * sum / n_events;
  if (n_events < 2)
    result.sigma = result.mean;
  else
    result.sigma = std::sqrt(
        (prefac * prefac * sum2 / n_events - result.mean * result.mean) /
        (n_events - 1));

  result.n_nonzero = n_passed;

#if !NDEBUG
  println("Number of nonzero events ", n_passed);
  println("Sampling efficiency ",
          n_passed / (double)(n_batches * evt.batch_size()));
#endif

  return result;
}
