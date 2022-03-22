#include <cstdlib>

#include "colour_factors.h"
#include "cuts.h"
#include "event_data.h"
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

  std::srand(0);

  const Process proc {s.process};

  const Melia_permutations perm {proc};

  const int n_perm {perm.n()};
  const Colour_factors cf {proc.uid(), n_perm, s};

  const int n_ptcl {proc.n_ptcl()};
  const int n_currents = (proc.n_ptcl() * (proc.n_ptcl() - 1)) / 2;
  const int n_random_numbers_per_event = 4 * (n_ptcl - 2);
  Event_data evt {n_ptcl, n_currents, n_random_numbers_per_event, s.batch_size};

  int n_passed = 0;
  Massless_rambo rambo {n_ptcl, 14000};
  Cuts cuts {n_ptcl, 20.0, 2.5, 0.4};

  for (int b {0}; b < s.n_batches; ++b) {
    println("Batch ", b);
    fill_random_numbers(evt);
    rambo.fill_momenta(evt);
    for (int ptcl {0}; ptcl < n_ptcl; ++ptcl) {
      evt.debug_p(0, ptcl);
    }
    n_passed += cuts.apply(evt);
    rambo.update_weights(evt);

    for (int p {0}; p < n_perm; ++p) {
      // Fetch current permuation
      print("Permutation ");
      for (int i {0}; i < n_ptcl; ++i) {
        print(perm.get(p, i), ' ');
      }
      println();
    }
  }

  println("Sampling efficiency ",
          n_passed / (double)(s.n_batches * s.batch_size));

  return EXIT_SUCCESS;
}
