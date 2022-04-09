#include "recursion.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "melia_permutations.h"
#include "print.h"
#include "vec4.h"

constexpr int No_particle = -100;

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
  Helicity helicity {Helicity::unset};
  const bool should_resolve_helicity {
      hel_conf.mode() == Helicity_mode::summing ||
      hel_conf.mode() == Helicity_mode::cached_summing};
  for (int to {0}; to < n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    for (int i {0}; i < batch_size; ++i) {
      if (should_resolve_helicity) {
        helicity = hel_conf.helicity(evt, i, from);
      }
      evt.set_internal_c(i, to, evt.c(i, from, helicity));
    }
    evt.internal_ptcl(to) = evt.ptcl(from);
  }

  // Set all unknown internal currents to zero.
  for (int to {n - 1}; to < n * (n - 1) / 2; ++to) {
    for (int i {0}; i < batch_size; ++i) {
      evt.internal_c0(i, to) = 0.0;
      evt.internal_c1(i, to) = 0.0;
      evt.internal_c2(i, to) = 0.0;
      evt.internal_c3(i, to) = 0.0;
    }
  }
}

  inline std::vector<int> diagonal_indizes(int k, int l){
    std::vector<int> v;
    v.push_back(k);
    for(int i(1); i<=l-k; ++i)
      v.push_back(k+i);
    return v;
  }

void BG_recursion::perform(Event_data& evt) const
{
  // Iterate diagonals of the current matrix.
  for (int m {1}; m < n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {
      const int current {index(k, k + m)};
#ifdef DEBUG_BG
      std::cout << "\x1B[32m";
      std::cout << "internal J[" << index(k, k + m) << "]";
      // first list all indizes for J[k, l=k+m]
      std::cout << " -> (" << k;
      for (int i(1); i <= m; ++i)
        std::cout << "," << k + i;
      std::cout << ") {";
      // now list all subcurrents J[k, i] and J[i+1,k+m] and their indizes
      for (int i = k; i < k + m; i++) {
        std::cout << "J[" << index(k, i) << "]xJ[" << index(i + 1, k + m)
                  << "] -> (";
        for (auto idx : diagonal_indizes(k, i)) {
          std::cout << idx << ",";
        }
        std::cout << ")x(";
        for (auto idx : diagonal_indizes(i + 1, k + m)) {
          std::cout << idx << ",";
        }
        std::cout << "), ";
      }
      std::cout << "}\033[0m\n";
#endif
      evt.internal_ptcl(current) = No_particle;
      // Iterate possible three vertices.
      for (int i {k}; i < k + m; i++) {
        evaluate_3_vertex(evt, index(k, i), index(i + 1, k + m), current);

        // Iterate possible four vertices.
        for (int j {i + 1}; j < k + m; j++) {
          evaluate_4_vertex(evt, index(k, i), index(i + 1, j),
                            index(j + 1, k + m), current);
        }
      }
      if (evt.internal_ptcl(current) == No_particle)
        continue;
      if (m < n - 2)
        evaluate_propagator(evt, current);
#ifdef DEBUG_BG
        std::cout << "  RESULT\n    ";
        std::cout << evt.internal_c(0, index(k,k+m));
        std::cout << std::endl;
#endif
    }
  }
}

void BG_recursion::fill_matrix_elements(Event_data& evt,
                                        const Helicity_configurations& hel_conf,
                                        const Melia_permutations& perm,
                                        int perm_idx) const
{
  const int final_idx {perm.get_final()};
  const int pb {evt.ptcl(final_idx)};
  const double perm_sign {perm.sign(perm_idx)};

  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {

    const CVec4 ja {evt.internal_c(evt_idx, n * (n - 1) / 2 - 1)};
    if (hel_conf.mode() == Helicity_mode::cached_summing) {
      CVec4 jb_minus {evt.c(evt_idx, final_idx, Helicity::minus)};
      CVec4 jb_plus {evt.c(evt_idx, final_idx, Helicity::plus)};
      C me_minus, me_plus;
      if (pb != 0) {
        me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1] + ja[2] * jb_plus[2] +
                  ja[3] * jb_plus[3];
        me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1] +
                   ja[2] * jb_minus[2] + ja[3] * jb_minus[3];
      }
      else {
        me_plus = ja * jb_plus;
        me_minus = ja * jb_minus;
      }
      evt.me_real(evt_idx, perm_idx) = perm_sign * me_plus.real();
      evt.me_imag(evt_idx, perm_idx) = perm_sign * me_plus.imag();
      evt.alt_me_real(evt_idx, perm_idx) = perm_sign * me_minus.real();
      evt.alt_me_imag(evt_idx, perm_idx) = perm_sign * me_minus.imag();
    }
    else {
      Helicity h {Helicity::unset};
      if (hel_conf.mode() == Helicity_mode::summing) {
        h = hel_conf.helicity(evt, evt_idx, final_idx);
      }
      const CVec4 jb {evt.c(evt_idx, final_idx, h)};
      C me;
      if (pb != 0) {
        // We can not use the "*"-operator of the CVec4 class here, because
        // this is a spinor scalar product, not a Lorentz scalar product.
        // TODO: This exposes a problem when using CVec4 for everything,
        // restructure and use CVec4 and Dirac_spinor classes instead,
        // or have a metric member in CVec4, which must be set during
        // initialisation (e.g. by passing a particle).
        me = ja[0] * jb[0] + ja[1] * jb[1] + ja[2] * jb[2] +
          ja[3] * jb[3];
      } else {
        me = ja * jb;
      }
      evt.me_real(evt_idx, perm_idx) = perm_sign * me.real();
      evt.me_imag(evt_idx, perm_idx) = perm_sign * me.imag();
    }
  }
}

void BG_recursion::evaluate_propagator(Event_data& evt, int i) const
{
  const int p {evt.internal_ptcl(i)};
  const int batch_size {evt.batch_size()};
  if (p == 0) {
    // Gluon propagator
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      Vec4 mom {evt.internal_p(evt_idx, i)};
      double prop {1.0 / mom.abs2()};
#ifdef DEBUG_BG
  std::cout << "  " << "PROPAGATOR: Boson" << std::endl;
  std::cout << "    " << "in = " <<
    evt.internal_c(evt_idx, i) << std::endl;
  std::cout << "    " << "prop = " << prop << std::endl;
#endif
      evt.internal_c0(evt_idx, i) *= prop;
      evt.internal_c1(evt_idx, i) *= prop;
      evt.internal_c2(evt_idx, i) *= prop;
      evt.internal_c3(evt_idx, i) *= prop;
    }
  }
  else {
    // Quark propagator
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      Vec4 mom {evt.internal_p(evt_idx, i)};
      C prefac {1i / mom.abs2()};
      double p_plus {mom.p_plus()};
      double p_minus {mom.p_minus()};
      C p_perp {mom[1] + 1i * mom[2]};
      C p_perp_star {std::conj(p_perp)};
      CVec4 s {evt.internal_c(evt_idx, i)};
      CVec4 j;
      if (p > 0) {
        // ubar * pslash
        j[0] = s[2] * p_plus + s[3] * p_perp;
        j[1] = s[2] * p_perp_star + s[3] * p_minus;
        j[2] = s[0] * p_minus - s[1] * p_perp;
        j[3] = -s[0] * p_perp_star + s[1] * p_plus;
      }
      else {
        // (-pslash) * v
        j[0] = -s[2] * p_minus + s[3] * p_perp_star;
        j[1] = s[2] * p_perp - s[3] * p_plus;
        j[2] = -s[0] * p_plus - s[1] * p_perp_star;
        j[3] = -s[0] * p_perp - s[1] * p_minus;
      }
#ifdef DEBUG_BG
  std::cout << "  " << "PROPAGATOR: Fermion" << std::endl;
  std::cout << "    in = " << evt.internal_c(evt_idx, i);
  std::cout << "\n    " << "prop = " << prefac << std::endl;
#endif
      evt.internal_c0(evt_idx, i) = prefac * j[0];
      evt.internal_c1(evt_idx, i) = prefac * j[1];
      evt.internal_c2(evt_idx, i) = prefac * j[2];
      evt.internal_c3(evt_idx, i) = prefac * j[3];
    }
  }
}

void BG_recursion::evaluate_3_vertex(Event_data& evt, int i1, int i2,
                                     int i3) const
{
  int p1 {evt.internal_ptcl(i1)};
  int p2 {evt.internal_ptcl(i2)};

  const int batch_size {evt.batch_size()};

  if (p1 == 0 && p2 == 0) {
    // Gluon-gluon vertex
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      CVec4 ja {evt.internal_c(evt_idx, i1)};
      CVec4 jb {evt.internal_c(evt_idx, i2)};
      Vec4 pa {evt.internal_p(evt_idx, i1)};
      Vec4 pb {evt.internal_p(evt_idx, i2)};

      CVec4 jc = ja * (pb + pb + pa) * jb;
      jc += (ja * jb) * (pa - pb);
      jc -= jb * (pa + pa + pb) * ja;
#ifdef DEBUG_BG
  std::cout << "  " << "VERTEX: VVV, {" << i1 << ", " << i2 << "}" << std::endl
            << "    " << "ja = " << ja << std::endl
            << "    " << "jb = " << jb << std::endl
            << "    " << "jc = " << jc << std::endl
            << "    " << "jc*c = " << jc*(-1.0) << std::endl;
#endif
      jc *= -1.0;

      evt.internal_c0(evt_idx, i3) += jc[0];
      evt.internal_c1(evt_idx, i3) += jc[1];
      evt.internal_c2(evt_idx, i3) += jc[2];
      evt.internal_c3(evt_idx, i3) += jc[3];
    }
    evt.internal_ptcl(i3) = 0;
  }
  else if (p1 == 0 || p2 == 0) {
    // Quark-gluon vertex
    // For additional minus sign depending on the ordering, see (A.1c) in
    // arXiv:1507.00332v3.
    double sign = 1.0;
    if (p2 == 0) {
      if (p1 > 0) sign = -1.0;
    } else {
      // Reorder to put the gluon at position 2
      std::swap(i1, i2);
      std::swap(p1, p2);
      if (p1 < 0) sign = -1.0;
    }
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      // Obtain quark spinor s and gluon 4-vector j
      CVec4 s {evt.internal_c(evt_idx, i1)};
      CVec4 j {evt.internal_c(evt_idx, i2)};

      // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
      C j_plus {j.p_plus()};
      C j_minus {j.p_minus()};
      C j_perp {j[1] + 1i * j[2]};
      C j_perp_star {j[1] - 1i * j[2]};
      CVec4 s_new;
      if (p1 > 0) {
        // ubar-j vertex
        s_new[0] = s[2] * j_plus + s[3] * j_perp;
        s_new[1] = s[2] * j_perp_star + s[3] * j_minus;
        s_new[2] = s[0] * j_minus - s[1] * j_perp;
        s_new[3] = -s[0] * j_perp_star + s[1] * j_plus;
      }
      else {
        // j-v vertex
        s_new[0] = s[2] * j_minus - s[3] * j_perp_star;
        s_new[1] = -s[2] * j_perp + s[3] * j_plus;
        s_new[2] = s[0] * j_plus + s[1] * j_perp_star;
        s_new[3] = s[0] * j_perp + s[1] * j_minus;
      }
#ifdef DEBUG_BG
  std::cout << "  " << "VERTEX: FVF, {" << i1 << ", " << i2 << "}"<<std::endl
            << "    " << "u1 = " << j << std::endl
            << "    " << "v2 = " << j << std::endl
            << "    " << "u3 = " << s_new << std::endl
            << "    " << "sign = " << sign << std::endl
            << "    " << "u3*c = " << s_new*1i*sign << std::endl;
#endif
      s_new *= 1i * sign;
      evt.internal_c0(evt_idx, i3) += s_new[0];
      evt.internal_c1(evt_idx, i3) += s_new[1];
      evt.internal_c2(evt_idx, i3) += s_new[2];
      evt.internal_c3(evt_idx, i3) += s_new[3];
    }
    evt.internal_ptcl(i3) = p1;
  }
  else if (p1 > 0 && p1 == -p2) {
    // Quark-antiquark vertex
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      CVec4 u {evt.internal_c(evt_idx, i1)};
      CVec4 v {evt.internal_c(evt_idx, i2)};

      // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
      C u0v2 {u[0] * v[2]};
      C u1v3 {u[1] * v[3]};
      C u0v3 {u[0] * v[3]};
      C u1v2 {u[1] * v[2]};
      C u2v0 {u[2] * v[0]};
      C u3v1 {u[3] * v[1]};
      C u2v1 {u[2] * v[1]};
      C u3v0 {u[3] * v[0]};
      CVec4 j {u0v2 + u1v3 + u2v0 + u3v1, u0v3 + u1v2 - u2v1 - u3v0,
               1i * (u1v2 - u0v3 + u2v1 - u3v0), u0v2 - u1v3 - u2v0 + u3v1};
#ifdef DEBUG_BG
  std::cout << "  " << "VERTEX: FFV, {" << i1 << ", " << i2 << "}" << std::endl
            << "    " << "u1 = " << u << std::endl
            << "    " << "u2 = " << v << std::endl
            << "    " << "v3 = " << j << std::endl
            << "    " << "v3*c = " << j*1.0 << std::endl;
#endif
      j *= 1.0;

      evt.internal_c0(evt_idx, i3) += j[0];
      evt.internal_c1(evt_idx, i3) += j[1];
      evt.internal_c2(evt_idx, i3) += j[2];
      evt.internal_c3(evt_idx, i3) += j[3];
    }
    evt.internal_ptcl(i3) = 0;
  }
}

void BG_recursion::evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3,
                                     int i4) const
{
  const int p1 {evt.internal_ptcl(i1)};
  const int p2 {evt.internal_ptcl(i2)};
  const int p3 {evt.internal_ptcl(i3)};

  if (p1 == 0 && p2 == 0 && p3 == 0) {
    // Gluon-gluon-gluon vertex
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
    evt.internal_ptcl(i4) = 0;
  }
}
