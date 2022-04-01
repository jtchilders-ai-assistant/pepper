#include "recursion.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "melia_permutations.h"
#include "print.h"

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Melia_permutations& perm, int perm_index) const
{
  const int batch_size {evt.batch_size()};

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < n - 1; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      const int from {perm.get(perm_index, to + 1)};
      evt.internal_e(i, to) = evt.e(i, from);
      evt.internal_px(i, to) = evt.px(i, from);
      evt.internal_py(i, to) = evt.py(i, from);
      evt.internal_pz(i, to) = evt.pz(i, from);
    }
  }

  // Calculate intermal momenta sums.
  for (int d {0}, from2 {1}, to {n - 1}; d < n - 1; ++d) {
    // d gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < n - 2 - d; from1++, from2++, to++) {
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

  // Copy external helicity states into internal current storage re-ordered
  // according to the permutation, leaving out the state of the particle which
  // takes part in the final contraction only. This is very similar to copying
  // the external momenta. The only difference is that in case of helicity
  // summing, we must copy the correct state according to the current helicity
  // configuration.
  Helicity helicity {Helicity::random};
  for (int to {0}; to < n - 1; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      const int from {perm.get(perm_index, to + 1)};
      if (hel_conf.mode() != Helicity_mode::sampling) {
        helicity = hel_conf.helicity(evt, i, from);
      }
      evt.set_internal_c(i, to, evt.c(i, from, helicity));
    }
  }
}

void BG_recursion::perform(Event_data& evt) const
{
  // Iterate diagonals of the current matrix.
  for (int m {1}; m < n; m++) {

    // TODO: Monitor if a diagonal is zero and bail out early as in v1?

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {

      // Iterate possible three vertices.
      for (int i {k}; i < k + m; i++) {
        // TODO: evaluate three vertex

        // Iterate possible four vertices.
        for (int j {i + 1}; j < k + m; j++) {
          // TODO: evaluate three vertex
        }
      }
      if (m < n - 2)
        evaluate_propagator(evt, index(k, k + m));
    }
  }
}

void BG_recursion::evaluate_propagator(Event_data& evt, int idx) const
{
  const int batch_size {evt.batch_size()};
  for (int i {0}; i < batch_size; ++i) {
    Vec4 mom {evt.internal_p(i, idx)};
    double prop {1.0 / mom.abs2()};
    evt.internal_c0(i, idx) *= prop;
    evt.internal_c1(i, idx) *= prop;
    evt.internal_c2(i, idx) *= prop;
    evt.internal_c3(i, idx) *= prop;
  }
}
