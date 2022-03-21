#include <cstdlib>

#include "colour_factors.h"
#include "event_data.h"
#include "melia_permutations.h"
#include "print.h"
#include "process.h"
#include "settings.h"
#include "rambo.h"
#include "rng.h"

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
  Event_data evt {proc.n_ptcl(), n_currents, s.batch_size};

  Massless_rambo rambo {n_ptcl, 14000};

  for (int b {0}; b < s.n_batches; ++b) {
    println("Batch ", b);
    fill_random_numbers(evt);
    rambo.fill_weights(evt);
    println(evt.w);

    for (int p {0}; p < n_perm; ++p) {
      // Fetch current permuation
      print("Permutation ");
      for (int i {0}; i < n_ptcl; ++i) {
        print(perm.get(p, i), ' ');
      }
      println();
    }
  }

  return EXIT_SUCCESS;
}
