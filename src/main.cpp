#include <cstdlib>

#include "colour_factors.h"
#include "cuts.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "melia_permutations.h"
#include "print.h"
#include "process.h"
#include "rambo.h"
#include "rng.h"
#include "settings.h"

int main(int argc, char* argv[])
{
  Settings s;
  s.read(argc, argv);

  init_random_seed();

  const Process proc {s.process};

  const Melia_permutations perm {proc};

  const int n_perm {perm.n()};
  const Colour_factors cf {proc.uid(), n_perm, s};

  const int n_me {n_perm *
                  (s.helicity_mode == Helicity_mode::cached_summing ? 2 : 1)};
  const int n_ptcl {proc.n_ptcl()};
  int n_currents = (n_ptcl * (n_ptcl - 1)) / 2;
  int n_external_currents = 0;
  int n_random_numbers_per_event = 4 * (n_ptcl - 2);
  if (s.helicity_mode == Helicity_mode::sampling) {
    // For helicity sampling, we need a random number per event to sample its
    // helicity configuration, and we need to hold the corresponding external
    // states.
    n_random_numbers_per_event++;
    n_external_currents = n_ptcl;
  }
  else {
    // For helicity summing, we want to precalculate and hold external states
    // in both their "+" and "-" helicities.
    n_external_currents = 2 * n_ptcl;
  }
  Event_data evt {
      n_ptcl, n_currents, n_external_currents, n_random_numbers_per_event,
      n_perm, n_me,       s.batch_size};

  int n_passed = 0;
  Massless_rambo rambo {n_ptcl, 14000};
  Cuts cuts {n_ptcl, 20.0, 2.5, 0.4};

  Helicity_configurations hel_conf {s.helicity_mode, n_ptcl};

  for (int b {0}; b < s.n_batches; ++b) {
    println("Batch ", b);
    fill_random_numbers(evt);
    rambo.fill_momenta(evt);
    evt.debug_p(0);
    n_passed += cuts.apply(evt);
    rambo.update_weights(evt);

    if (s.helicity_mode != Helicity_mode::sampling) {
      hel_conf.precalculate_all_external_states(evt, proc);
      evt.debug_c(0);
    }

    for (hel_conf.reset(); hel_conf.advance();) {

      if (s.helicity_mode == Helicity_mode::sampling) {
        hel_conf.precalculate_external_states(evt, proc);
        evt.debug_c(0);
      }

      for (int p {0}; p < n_perm; ++p) {
        // Fetch current permutation
        print("Permutation ");
        for (int i {0}; i < n_ptcl; ++i) {
          print(perm.get(p, i), ' ');
        }
        println();
      }
    }
  }

  println("Sampling efficiency ",
          n_passed / (double)(s.n_batches * s.batch_size));

  return EXIT_SUCCESS;
}
