#include "recursion.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "melia_permutations.h"
#include "print.h"
#include "vec4.h"

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Melia_permutations& perm, int perm_idx) const
{
  const int batch_size {evt.batch_size()};

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < n - 1; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      const int from {perm.get(perm_idx, to + 1)};
      evt.internal_e(i, to) = evt.e(i, from);
      evt.internal_px(i, to) = evt.px(i, from);
      evt.internal_py(i, to) = evt.py(i, from);
      evt.internal_pz(i, to) = evt.pz(i, from);
    }
  }

  // Calculate internal momenta sums.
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
  // configuration. Also copy the particle type.
  Helicity helicity {Helicity::random};
  for (int to {0}; to < n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    for (int i {0}; i < batch_size; ++i) {
      if (hel_conf.mode() != Helicity_mode::sampling) {
        helicity = hel_conf.helicity(evt, i, from);
      }
      evt.set_internal_c(i, to, evt.c(i, from, helicity));
    }
    evt.internal_ptcl(to) = evt.ptcl(from);
  }

  // Set all unknow internal currents to zero.
  for (int to {n - 1}; to < n * (n - 1) / 2; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      evt.internal_c0(i, to) = 0.0;
      evt.internal_c1(i, to) = 0.0;
      evt.internal_c2(i, to) = 0.0;
      evt.internal_c3(i, to) = 0.0;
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
      const int current {index(k, k + m)};

      // Iterate possible three vertices.
      for (int i {k}; i < k + m; i++) {
        evaluate_3_vertex(evt, index(k, i), index(i + 1, k + m), current);

        // Iterate possible four vertices.
        for (int j {i + 1}; j < k + m; j++) {
          evaluate_4_vertex(evt, index(k, i), index(i + 1, j),
                            index(j + 1, k + m), current);
        }
      }
      if (m < n - 2)
        evaluate_propagator(evt, current);
    }
  }
}

void BG_recursion::fill_matrix_elements(Event_data& evt,
                                        const Helicity_configurations& hel_conf,
                                        const Melia_permutations& perm,
                                        int perm_idx) const
{
  // The index of the "final" current is contracted last never changes.
  const int final_index = perm.get(0, 0);

  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {

    const CVec4 ja {evt.internal_c(evt_idx, n * (n - 1) / 2 - 1)};
    if (hel_conf.mode() == Helicity_mode::cached_summing) {

      CVec4 jb {evt.c(evt_idx, final_index, Helicity::minus)};
      C me {ja * jb};
      evt.me_real(evt_idx, perm_idx) = me.real();
      evt.me_imag(evt_idx, perm_idx) = me.imag();

      jb = evt.c(evt_idx, final_index, Helicity::plus);
      me = ja * jb;
      evt.alt_me_real(evt_idx, perm_idx) = me.real();
      evt.alt_me_imag(evt_idx, perm_idx) = me.imag();
    }
    else {

      Helicity h {Helicity::random};
      if (hel_conf.mode() != Helicity_mode::sampling) {
        h = hel_conf.helicity(evt, evt_idx, final_index);
      }
      const CVec4 jb {evt.c(evt_idx, final_index, h)};
      const C me {ja * jb};
      evt.me_real(evt_idx, perm_idx) = me.real();
      evt.me_imag(evt_idx, perm_idx) = me.imag();
    }
  }
}

void BG_recursion::evaluate_propagator(Event_data& evt, int i) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    Vec4 mom {evt.internal_p(evt_idx, i)};
    double prop {1.0 / mom.abs2()};
    evt.internal_c0(evt_idx, i) *= prop;
    evt.internal_c1(evt_idx, i) *= prop;
    evt.internal_c2(evt_idx, i) *= prop;
    evt.internal_c3(evt_idx, i) *= prop;
  }
}

void BG_recursion::evaluate_3_vertex(Event_data& evt, int i1, int i2,
                                     int i3) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    CVec4 ja {evt.internal_c(evt_idx, i1)};
    CVec4 jb {evt.internal_c(evt_idx, i2)};
    Vec4 pa {evt.internal_p(evt_idx, i1)};
    Vec4 pb {evt.internal_p(evt_idx, i2)};

    CVec4 jc = ja * (pb + pb + pa) * jb;
    jc += (ja * jb) * (pa - pb);
    jc -= jb * (pa + pa + pb) * ja;
    jc *= -1.0;

    evt.internal_c0(evt_idx, i3) += jc[0];
    evt.internal_c1(evt_idx, i3) += jc[1];
    evt.internal_c2(evt_idx, i3) += jc[2];
    evt.internal_c3(evt_idx, i3) += jc[3];
  }
}

void BG_recursion::evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3,
                                     int i4) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    CVec4 ja {evt.internal_c(evt_idx, i1)};
    CVec4 jb {evt.internal_c(evt_idx, i2)};
    CVec4 jc {evt.internal_c(evt_idx, i3)};

    CVec4 j = 2.0 * (ja * jc) * jb;
    j -= (ja * jb) * jc;
    j -= (jc * jb) * ja;
    j *= 1.0;

    evt.internal_c0(evt_idx, i4) += j[0];
    evt.internal_c1(evt_idx, i4) += j[1];
    evt.internal_c2(evt_idx, i4) += j[2];
    evt.internal_c3(evt_idx, i4) += j[3];
  }
}
