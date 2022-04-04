#include "generator.h"
#include "print.h"
#include "rng.h"
#include "settings.h"

Generator::Generator(const Settings& s)
    : proc {s.process}, perm {proc}, colour_summer {proc.uid(), perm.n(), s},
      evt {proc.n_ptcl(), s.helicity_mode, perm.n(), s.batch_size},
      rambo {proc.n_ptcl(), 14000}, cuts {proc.n_ptcl(), 20.0, 2.5, 0.4},
      hel_conf {s.helicity_mode, proc.n_ptcl()}, bg {proc.n_ptcl()},
      avg_fac {proc.averaging_factor(hel_conf)}
{
  init_random_seed();
}

MC_result Generator::generate_batches(int n_batches)
{
  MC_result result;

  const int n_perm {perm.n()};
  int n_passed = 0;

  for (int b {0}; b < n_batches; ++b) {
    println("Batch ", b);
    fill_random_numbers(evt);
    rambo.fill_momenta(evt);
    n_passed += cuts.fill(evt);
    rambo.update_weights(evt);
    colour_summer.reset_me2(evt);

    if (hel_conf.mode() != Helicity_mode::sampling) {
      hel_conf.precalculate_all_external_states(evt, proc);
    }

    for (hel_conf.reset(); hel_conf.advance();) {

      hel_conf.debug_current(evt, 0);

      if (hel_conf.mode() == Helicity_mode::sampling) {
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
    evt.apply_me2_prefactor(avg_fac);
    println(evt.w(0) * evt.me2(0));
  }

  result.n_nonzero = n_passed;

  println("Sampling efficiency ",
          n_passed / (double)(n_batches * evt.batch_size()));

  return result;
}
