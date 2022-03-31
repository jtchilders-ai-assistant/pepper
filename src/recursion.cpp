#include "recursion.h"
#include "event_data.h"
#include "melia_permutations.h"
#include "print.h"

void prepare_recursion(Event_data& evt, const Melia_permutations& perm,
                       int perm_index)
{
  const int n_ptcl {evt.n_ptcl()};
  const int batch_size {evt.batch_size()};
  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < n_ptcl - 1; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      const int from {perm.get(perm_index, to + 1)};
      evt.internal_e(i, to) = evt.e(i, from);
      evt.internal_px(i, to) = evt.px(i, from);
      evt.internal_py(i, to) = evt.py(i, from);
      evt.internal_pz(i, to) = evt.pz(i, from);
    }
  }

  // Calculate intermal momenta sums.
  for (int d {0}, from2 {1}, to {n_ptcl - 1}; d < n_ptcl - 1; ++d) {
    // d gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < n_ptcl - 2 - d; from1++, from2++, to++) {
      for (int i {0}; i < batch_size; ++i) {
        evt.internal_e(i, to) =
            evt.internal_e(i, from1) + evt.internal_e(i, from2);
        evt.internal_px(i, to) =
            evt.internal_px(i, from1) + evt.internal_px(i, from2);
        evt.internal_py(i, to) =
            evt.internal_py(i, from1) + evt.internal_py(i, from2);
        evt.internal_pz(i, to) =
            evt.internal_pz(i, from1) + evt.internal_pz(i, from2);
      }
    }
    from2++;
  }
}
