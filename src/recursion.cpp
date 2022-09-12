#include "recursion.h"
#include "recursion_kernel.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "vec4.h"

#if CUDA_FOUND
#include "recursion.cuh"
#endif

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, int perm_idx) const
{
  const int batch_size {evt.batch_size()};
  const auto t0 = std::chrono::high_resolution_clock::now();

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
#if CUDA_FOUND
    d_copy_external_momenta<<<256, evt.batch_size() / 256>>>(*evt.d->d, 0, from, to);
    const int offset {256 * (evt.batch_size() / 256)};
    d_copy_external_momenta<<<1, evt.batch_size() % 256>>>(*evt.d->d, offset, from, to);
#else
    for (int i {0}; i < batch_size; ++i) {
      copy_external_momenta_kernel(evt, i, from, to);
    }
#endif
  }

  CUDA_CALL(cudaDeviceSynchronize());

  // Calculate internal momenta sums.
  for (int d {0}, from2 {1}, to {n - 1}; d < n - 2; ++d) {
    // d gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < n - 2 - d; from1++, from2++, to++) {
#if CUDA_FOUND
      d_calculate_internal_momenta_sums<<<256, evt.batch_size() / 256>>>(*evt.d->d, 0, from1, from2, to);
      const int offset {256 * (evt.batch_size() / 256)};
      d_calculate_internal_momenta_sums<<<1, evt.batch_size() % 256>>>(*evt.d->d, offset, from1, from2, to);
#else
      for (int i {0}; i < batch_size; ++i) {
        calculate_internal_momenta_sums_kernel(evt, i, from1, from2, to);
      }
#endif
    }
    CUDA_CALL(cudaDeviceSynchronize());
    from2++;
  }

  // Copy external helicity states into internal current storage re-ordered
  // according to the permutation, leaving out the state of the particle which
  // takes part in the final contraction only. This is very similar to copying
  // the external momenta. The only difference is that in case of helicity
  // summing, we must copy the correct state according to the current helicity
  // configuration. Also copy the particle type.
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};
  for (int to {0}; to < n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    const Ptcl_num ptcl {evt.ptcl(from)};
    const Helicity h {hel_conf.helicity(from)};
    evt.helicity(to) = h;
    Helicity h_for_access {h};
    if (!should_resolve_helicity) {
      // To access currents with sampled helicities, we need to use unset.
      h_for_access = Helicity::unset;
    }
#if CUDA_FOUND
      d_copy_external_helicity_states<<<256, evt.batch_size() / 256>>>(
          *evt.d->d, 0, ptcl, from, to, h_for_access);
      const int offset {256 * (evt.batch_size() / 256)};
      d_copy_external_helicity_states<<<1, evt.batch_size() % 256>>>(
          *evt.d->d, offset, ptcl, from, to, h_for_access);
#else
    for (int i {0}; i < batch_size; ++i) {
      copy_external_helicity_states_kernel(evt, i, ptcl, from, to,
                                           h_for_access);
    }
#endif
    evt.internal_ptcl(to) = ptcl;
  }

  CUDA_CALL(cudaDeviceSynchronize());

  const auto t1 = std::chrono::high_resolution_clock::now();
  preparation_kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_momenta_from_device();
  evt.pull_currents_from_device();
}

void BG_recursion::reset_internal_currents(Event_data& evt)
{
  // After resetting everything to zero, there will be nothing left to re-use.
  min_row = 0;
  min_column = 0;

  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int to {n - 1}; to < n * (n - 1) / 2; ++to) {
    RUN_KERNEL(reset_internal_currents_kernel, evt, to);
  }
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  internal_current_resets_kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  for (int to {n - 1}; to < n * (n - 1) / 2; ++to) {
    evt.pull_current_from_device(to);
  }
}

void BG_recursion::reset_internal_currents_for_qed_dependants(Event_data& evt)
{
  // We can re-use everything that is not directly affected by the EW
  // propagator; find where that propagator enters the recursion and adapt
  // min_row and min_column accordingly to restrict the recursion to the
  // currents that are directly affected.
  min_row = 0;
  min_column = 0;
  for (int to {0}; to < n - 1; ++to) {
    const Ptcl_num ptcl {evt.internal_ptcl(to)};
    if (!is_lepton(ptcl))
      continue;
    min_row = row(to);
    min_column = column(to, 0) + 1;
    break;
  }

  // Now set everything to zero which has to be recalculated.

  // Iterate diagonals of the current matrix.
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int m {1}; m < n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {

      // Ignore currents that should be left intact.
      if (row(k) < min_row)
        continue;
      if (column(m, k) < min_column)
        continue;

      const int current {index(k, k + m)};
      RUN_KERNEL(reset_internal_currents_kernel, evt, current);
    }
  }
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  internal_current_resets_kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);


  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  for (int m {1}; m < n; m++) {
    for (int k {0}; k < n - m - 1; k++) {
      if (row(k) < min_row)
        continue;
      if (column(m, k) < min_column)
        continue;
      const int current {index(k, k + m)};
      evt.pull_current_from_device(current);
    }
  }
}

inline std::vector<int> diagonal_indizes(int k, int l)
{
  std::vector<int> v;
  v.push_back(k);
  for (int i(1); i <= l - k; ++i)
    v.push_back(k + i);
  return v;
}

void BG_recursion::perform(Event_data& evt) const
{
  // Iterate diagonals of the current matrix.
  for (int m {1}; m < n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {

      // Ignore currents that should be left intact.
      if (min_row != 0 && row(k) < min_row)
        continue;
      if (min_column != 0 && column(m, k) < min_column)
        continue;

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
      evt.internal_ptcl(current) = NO_PTCL;
      // Iterate possible three vertices.
      for (int i {k}; i < k + m; i++) {
        evaluate_3_vertex(evt, index(k, i), index(i + 1, k + m), current);

        // Iterate possible four vertices.
        for (int j {i + 1}; j < k + m; j++) {
          evaluate_4_vertex(evt, index(k, i), index(i + 1, j),
                            index(j + 1, k + m), current);
        }
      }
      if (evt.internal_ptcl(current) == NO_PTCL)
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

void BG_recursion::reset_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  if (hel_conf.settings().cached_summing()) {
    evt.reset_alt_me(qcd_perm_idx);

    // TODO: Later, there will be no need to copy back into host memory,
    // but for now, we need this for our iterative porting.
    evt.pull_alt_me_from_device(qcd_perm_idx);
  }
  evt.reset_me(qcd_perm_idx);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_me_from_device(qcd_perm_idx);
}

void BG_recursion::update_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int qcd_perm_idx) const
{
  const int last_idx {n * (n - 1) / 2 - 1};
  const int final_idx {perm.get_final()};
  const Ptcl_num pb {evt.ptcl(final_idx)};
  const double perm_sign {perm.sign(qcd_perm_idx)};
  const Helicity last_h {evt.helicity(last_idx)};
  const int batch_size {evt.batch_size()};
  if (hel_conf.settings().cached_summing()) {
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      if (evt.w(evt_idx) == 0.0)
        continue;
      const CVec4 ja {evt.internal_c(evt_idx, last_idx)};
      const CVec4 jb_minus {evt.c(evt_idx, final_idx, Helicity::minus)};
      const CVec4 jb_plus {evt.c(evt_idx, final_idx, Helicity::plus)};
      C me_minus {0.0, 0.0};
      C me_plus {0.0, 0.0};
      if (pb != GLUON) {
        if (mass(pb) == 0.0) {
          if (Helicity::minus != last_h) {
            me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1];
          }
          else {
            me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1];
          }
        }
        else {
          me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1] +
                    ja[2] * jb_plus[2] + ja[3] * jb_plus[3];
          me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1] +
                     ja[2] * jb_minus[2] + ja[3] * jb_minus[3];
        }
      }
      else {
        me_plus = ja * jb_plus;
        me_minus = ja * jb_minus;
      }
      evt.me_real(evt_idx, qcd_perm_idx) += perm_sign * me_plus.real();
      evt.me_imag(evt_idx, qcd_perm_idx) += perm_sign * me_plus.imag();
      evt.alt_me_real(evt_idx, qcd_perm_idx) += perm_sign * me_minus.real();
      evt.alt_me_imag(evt_idx, qcd_perm_idx) += perm_sign * me_minus.imag();
    }
    return;
  }
  const Helicity final_h {hel_conf.helicity(final_idx)};
  Helicity h_for_access {Helicity::unset};
  if (hel_conf.settings().treatment == Helicity_treatment::summed) {
    h_for_access = final_h;
  }
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const CVec4 ja {evt.internal_c(evt_idx, last_idx)};
    const CVec4 jb {evt.c(evt_idx, final_idx, h_for_access)};
    C me {0.0};
    if (pb != GLUON) {
      if (mass(pb) == 0.0) {
        if (final_h != last_h)
          me = ja[0] * jb[0] + ja[1] * jb[1];
      }
      else {
        me = ja[0] * jb[0] + ja[1] * jb[1] + ja[2] * jb[2] + ja[3] * jb[3];
      }
    }
    else {
      me = ja * jb;
    }
    evt.me_real(evt_idx, qcd_perm_idx) += perm_sign * me.real();
    evt.me_imag(evt_idx, qcd_perm_idx) += perm_sign * me.imag();
  }
}

void BG_recursion::evaluate_propagator(Event_data& evt, int i) const
{
  const Ptcl_num p {evt.internal_ptcl(i)};
  const double m {mass(p)};
  if (m == 0.0) {
    if (is_boson(p)) {
      evaluate_massless_boson_propagator(evt, i);
    }
    else {
      evaluate_massless_quark_propagator(evt, i, p);
    }
  }
  else {
    const double width {WIDTHS[std::abs(p)]};
    const C complex_mass2 {m * m, -m * width};
    if (is_boson(p)) {
      evaluate_massive_boson_propagator(evt, i, complex_mass2);
    }
    else {
      evaluate_massive_quark_propagator(evt, i, p, complex_mass2);
    }
  }
}

void BG_recursion::evaluate_massless_boson_propagator(Event_data& evt,
                                                      int i) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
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

void BG_recursion::evaluate_massive_boson_propagator(
    Event_data& evt, int i, const C& complex_mass2) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const Vec4 mom {evt.internal_p(evt_idx, i)};
    const C prop {1.0 / (mom.abs2() - complex_mass2)};
#ifdef DEBUG_BG
    std::cout << "  "
              << "PROPAGATOR: Boson" << std::endl;
    std::cout << "    "
              << "in = " << evt.internal_c(evt_idx, i) << std::endl;
    std::cout << "    "
              << "prop = " << prop << std::endl;
#endif
    evt.internal_c0(evt_idx, i) *= prop;
    evt.internal_c1(evt_idx, i) *= prop;
    evt.internal_c2(evt_idx, i) *= prop;
    evt.internal_c3(evt_idx, i) *= prop;
  }
}

void BG_recursion::evaluate_massless_quark_propagator(Event_data& evt, int i,
                                                      Ptcl_num p) const
{
  const Helicity h {evt.helicity(i)};
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const Vec4 mom {evt.internal_p(evt_idx, i)};
    const C prefac {1i / mom.abs2()};
    const double p_plus {mom.p_plus()};
    const double p_minus {mom.p_minus()};
    const C p_perp {mom[1] + 1i * mom[2]};
    const C p_perp_star {Complex::conj(p_perp)};
    const C s0 {evt.internal_c0(evt_idx, i)};
    const C s1 {evt.internal_c1(evt_idx, i)};
    C upper, lower;
    if (p > 0) {
      // ubar * pslash
      if (h == Helicity::plus) {
        upper = s0 * p_plus + s1 * p_perp;
        lower = s0 * p_perp_star + s1 * p_minus;
      }
      else {
        upper = s0 * p_minus - s1 * p_perp;
        lower = -s0 * p_perp_star + s1 * p_plus;
      }
    }
    else {
      // (-pslash) * v
      if (h == Helicity::plus) {
        upper = -s0 * p_minus + s1 * p_perp_star;
        lower = s0 * p_perp - s1 * p_plus;
      }
      else {
        upper = -s0 * p_plus - s1 * p_perp_star;
        lower = -s0 * p_perp - s1 * p_minus;
      }
    }
#ifdef DEBUG_BG
    std::cout << "  " << "PROPAGATOR: Fermion" << std::endl;
    std::cout << "    in = " << evt.internal_c(evt_idx, i);
    std::cout << "\n    " << "prop = " << prefac << std::endl;
#endif
    if (h == Helicity::plus) {
      evt.internal_c0(evt_idx, i) = prefac * upper;
      evt.internal_c1(evt_idx, i) = prefac * lower;
    }
    else {
      evt.internal_c0(evt_idx, i) = prefac * upper;
      evt.internal_c1(evt_idx, i) = prefac * lower;
    }
    evt.internal_c2(evt_idx, i) = 0.0;
    evt.internal_c3(evt_idx, i) = 0.0;
  }
}

void BG_recursion::evaluate_massive_quark_propagator(
    Event_data& evt, int i, Ptcl_num p, const C& complex_mass2) const
{
  const C complex_mass {Complex::sqrt(complex_mass2)};
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const Vec4 mom {evt.internal_p(evt_idx, i)};
    const C prefac {1i / (mom.abs2() - complex_mass2)};
    const double p_plus {mom.p_plus()};
    const double p_minus {mom.p_minus()};
    const C p_perp {mom[1] + 1i * mom[2]};
    const C p_perp_star {Complex::conj(p_perp)};
#ifdef DEBUG_BG
    std::cout << "  " << "PROPAGATOR: Fermion (massive)" << std::endl;
    std::cout << "    in = " << evt.internal_c(evt_idx, i);
    std::cout << "\n    " << "prop = " << prefac
              << " <- p^2 = "<< mom.abs2() << ", m = " << complex_mass << "\n";
    std::cout << "    pp = "<<p_plus<<", pm = "<<p_minus<<", pt = "<<p_perp<<"\n";
#endif
    CVec4 s {evt.internal_c(evt_idx, i)};
    CVec4 j;
    if (p > 0) {
      j[0] = s[2] * p_plus + s[3] * p_perp;
      j[1] = s[2] * p_perp_star + s[3] * p_minus;
      j[2] = s[0] * p_minus - s[1] * p_perp;
      j[3] = -s[0] * p_perp_star + s[1] * p_plus;
    }
    else {
      j[0] = -s[2] * p_minus + s[3] * p_perp_star;
      j[1] = s[2] * p_perp - s[3] * p_plus;
      j[2] = -s[0] * p_plus - s[1] * p_perp_star;
      j[3] = -s[0] * p_perp - s[1] * p_minus;
    }
    evt.set_internal_c(evt_idx, i, (j + complex_mass * s) * prefac);
  }
}

void BG_recursion::evaluate_3_vertex(Event_data& evt, int i1, int i2,
                                     int i3) const
{
  Ptcl_num p1 {evt.internal_ptcl(i1)};
  Ptcl_num p2 {evt.internal_ptcl(i2)};

  if (p1 == GLUON && p2 == GLUON) {
    evaluate_ggg_vertex(evt, i1, i2, i3);
  }
  else if ((p1 == GLUON && is_quark(p2)) || (p2 == GLUON && is_quark(p1))) {
    evaluate_fvf_vertex(evt, i1, i2, i3, p1, p2);
  }
  else if ((is_neutral_gauge_boson(p1) && is_fermion(p2)) ||
           (is_neutral_gauge_boson(p2) && is_fermion(p1))) {
    evaluate_fvf_vertex(evt, i1, i2, i3, p1, p2);
  }
  else if (p1 > 0 && p1 == -p2) {
    evaluate_ffv_vertex(evt, i1, i2, i3, p1);
  }
}

void BG_recursion::evaluate_ggg_vertex(Event_data& evt, int i1, int i2,
                                       int i3) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    CVec4 ja {evt.internal_c(evt_idx, i1)};
    CVec4 jb {evt.internal_c(evt_idx, i2)};
    Vec4 pa {evt.internal_p(evt_idx, i1)};
    Vec4 pb {evt.internal_p(evt_idx, i2)};

    Vec4 pab {pa + pb};
    CVec4 jc = ja * (pb + pab) * jb;
    jc += (ja * jb) * (pa - pb);
    jc -= jb * (pa + pab) * ja;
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
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = GLUON;
}

void BG_recursion::evaluate_fvf_vertex(Event_data& evt, int i1, int i2, int i3,
                                       Ptcl_num p1, Ptcl_num p2) const
{
  // For additional minus sign depending on the ordering, see (A.1c) in
  // arXiv:1507.00332v3. For photons, there is no such minus sign, since it is
  // an artifact of colour ordering.
  C coupling {0.0, 1.0};
  bool should_swap {false};
  if (p2 == GLUON) {
    if (p1 > 0)
      coupling *= -1.0;
  }
  else if (p1 == GLUON) {
    should_swap = true;
    if (p2 < 0)
      coupling *= -1.0;
  }
  else if (is_neutral_gauge_boson(p1)) {
    should_swap = true;
  }
  if (should_swap) {
    // Reorder to put the vector boson at position 2
    std::swap(i1, i2);
    std::swap(p1, p2);
  }
  if (p2 == Z) {
    evaluate_fzf_vertex(evt, i1, i2, i3, p1);
    return;
  }
  if (p2 == PHOTON) {
    // TODO: Should we not multiply by charge(p1) here, to take into account
    // the opposite charge of antiparticles? But then the result is not correct
    // anymore.
    coupling *= CHARGES[std::abs(p1)];
  }
  const double m {mass(p1)};
  if (m == 0.0) {
    evaluate_massless_qgq_vertex(evt, i1, i2, i3, p1, coupling);
  }
  else {
    evaluate_massive_qgq_vertex(evt, i1, i2, i3, p1, coupling);
  }
}

void BG_recursion::evaluate_massless_qgq_vertex(Event_data& evt, int i1, int i2,
                                                int i3, Ptcl_num p,
                                                const C& coupling) const
{
  const Helicity h {evt.helicity(i1)};
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    // Obtain quark spinor s and gluon 4-vector j
    const C s0 {evt.internal_c0(evt_idx, i1)};
    const C s1 {evt.internal_c1(evt_idx, i1)};
    CVec4 j {evt.internal_c(evt_idx, i2)};

    // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
    const C j_plus {j.p_plus()};
    const C j_minus {j.p_minus()};
    const C j_perp {j[1] + 1i * j[2]};
    const C j_perp_star {j[1] - 1i * j[2]};
    C upper, lower;
    if (p > 0) {
      // ubar-j vertex
      if (h == Helicity::plus) {
        upper = s0 * j_minus - s1 * j_perp;
        lower = -s0 * j_perp_star + s1 * j_plus;
      }
      else {
        upper = s0 * j_plus + s1 * j_perp;
        lower = s0 * j_perp_star + s1 * j_minus;
      }
    }
    else {
      // j-v vertex
      if (h == Helicity::plus) {
        upper = s0 * j_plus + s1 * j_perp_star;
        lower = s0 * j_perp + s1 * j_minus;
      }
      else {
        upper = s0 * j_minus - s1 * j_perp_star;
        lower = -s0 * j_perp + s1 * j_plus;
      }
    }
    upper *= coupling;
    lower *= coupling;
#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FVF, {" << i1 << ", " << i2 << "}"<<std::endl
              << "    " << "u1 = " << "(" << s0 << ", " << s1 << ")" << std::endl
              << "    " << "v2 = " << j << std::endl
              << "    " << "cpl = " << coupling << std::endl
              << "    " << "u3 = " << "(" << upper << ", " << lower << ")" << std::endl;
#endif
    evt.internal_c0(evt_idx, i3) += upper;
    evt.internal_c1(evt_idx, i3) += lower;
  }
  evt.helicity(i3) = h;
  evt.internal_ptcl(i3) = p;
}

void BG_recursion::evaluate_massive_qgq_vertex(Event_data& evt, int i1, int i2,
                                               int i3, Ptcl_num p,
                                               const C& coupling) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    // Obtain quark spinor s and gluon 4-vector j
    CVec4 s {evt.internal_c(evt_idx, i1)};
    CVec4 j {evt.internal_c(evt_idx, i2)};

    // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
    const C j_plus {j.p_plus()};
    const C j_minus {j.p_minus()};
    const C j_perp {j[1] + 1i * j[2]};
    const C j_perp_star {j[1] - 1i * j[2]};
    CVec4 s_new;
    if (p > 0) {
      s_new[0] = s[2] * j_plus + s[3] * j_perp;
      s_new[1] = s[2] * j_perp_star + s[3] * j_minus;
      s_new[2] = s[0] * j_minus - s[1] * j_perp;
      s_new[3] = -s[0] * j_perp_star + s[1] * j_plus;
    }
    else {
      s_new[0] = s[2] * j_minus - s[3] * j_perp_star;
      s_new[1] = -s[2] * j_perp + s[3] * j_plus;
      s_new[2] = s[0] * j_plus + s[1] * j_perp_star;
      s_new[3] = s[0] * j_perp + s[1] * j_minus;
    }
    s_new *= coupling;
#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FVF(massive), {" << i1 << ", " << i2 << "}"<<std::endl
              << "    " << "u1 = " << s << std::endl
              << "    " << "v2 = " << j << std::endl
              << "    " << "cpl = " << coupling << std::endl
              << "    " << "u3 = " << s_new << std::endl;
#endif
    evt.internal_c0(evt_idx, i3) += s_new[0];
    evt.internal_c1(evt_idx, i3) += s_new[1];
    evt.internal_c2(evt_idx, i3) += s_new[2];
    evt.internal_c3(evt_idx, i3) += s_new[3];
  }
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = p;
}

void BG_recursion::evaluate_fzf_vertex(Event_data& evt, int i1, int i2, int i3,
                                       Ptcl_num p) const
{
  const Helicity h {evt.helicity(i1)};
  const double charge {CHARGES[std::abs(p)]};
  C coupling;
  if ((p > 0) ^ (h == Helicity::minus)) {
    // right-handed current
    coupling = -1i * charge * stripped_g_ew_right;
  }
  else {
    // left-handed current
    const double weak_isospin {charge < 0 ? -0.5 : 0.5};
    coupling = 1i * (charge * stripped_g_ew_left_1 +
                     weak_isospin * stripped_g_ew_left_2);
  }
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    // Obtain fermion spinor s and Z-boson 4-vector j
    const C s0 {evt.internal_c0(evt_idx, i1)};
    const C s1 {evt.internal_c1(evt_idx, i1)};
    CVec4 j {evt.internal_c(evt_idx, i2)};

    // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
    const C j_plus {j.p_plus()};
    const C j_minus {j.p_minus()};
    const C j_perp {j[1] + 1i * j[2]};
    const C j_perp_star {j[1] - 1i * j[2]};
    C upper, lower;
    if (p > 0) {
      // ubar-j vertex
      if (h == Helicity::plus) {
        upper = s0 * j_minus - s1 * j_perp;
        lower = -s0 * j_perp_star + s1 * j_plus;
      }
      else {
        upper = s0 * j_plus + s1 * j_perp;
        lower = s0 * j_perp_star + s1 * j_minus;
      }
    }
    else {
      // j-v vertex
      if (h == Helicity::plus) {
        upper = s0 * j_plus + s1 * j_perp_star;
        lower = s0 * j_perp + s1 * j_minus;
      }
      else {
        upper = s0 * j_minus - s1 * j_perp_star;
        lower = -s0 * j_perp + s1 * j_plus;
      }
    }
    upper *= coupling;
    lower *= coupling;
#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FVF, {" << i1 << ", " << i2 << "}"<<std::endl
              << "    " << "u1 = " << "(" << s0 << ", " << s1 << ")" << std::endl
              << "    " << "v2 = " << j << std::endl
              << "    " << "cpl = " << coupling << std::endl
              << "    " << "u3 = " << "(" << upper << ", " << lower << ")" << std::endl;
#endif
    evt.internal_c0(evt_idx, i3) += upper;
    evt.internal_c1(evt_idx, i3) += lower;
  }
  evt.helicity(i3) = h;
  evt.internal_ptcl(i3) = p;
}

void BG_recursion::evaluate_ffv_vertex(Event_data& evt, int i1, int i2, int i3,
                                       Ptcl_num p) const
{
  Ptcl_num p3 {is_quark(p) ? GLUON : active_neutral_gauge_boson};
  if (p3 == Z) {
    evaluate_ffz_vertex(evt, i1, i2, i3);
  }
  else {
    const double m {mass(p)};
    if (m == 0.0) {
      evaluate_massless_ffv_vertex(evt, i1, i2, i3, p3);
    }
    else {
      evaluate_massive_ffv_vertex(evt, i1, i2, i3, p3);
    }
  }
}

void BG_recursion::evaluate_massless_ffv_vertex(Event_data& evt, int i1, int i2,
                                                int i3, Ptcl_num p3) const
{
  const Helicity h1 {evt.helicity(i1)};
  const Helicity h2 {evt.helicity(i2)};
  if (h1 == h2) {
    evt.internal_ptcl(i3) = NO_PTCL;
    return;
  }
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const C u0 {evt.internal_c0(evt_idx, i1)};
    const C u1 {evt.internal_c1(evt_idx, i1)};
    const C v0 {evt.internal_c0(evt_idx, i2)};
    const C v1 {evt.internal_c1(evt_idx, i2)};

    // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
    const C u0v0 {u0 * v0};
    const C u1v1 {u1 * v1};
    const C u0v1 {u0 * v1};
    const C u1v0 {u1 * v0};
    CVec4 j;
    if (h1 == Helicity::plus) {
      j[0] = u0v0 + u1v1;
      j[1] = u0v1 + u1v0;
      j[2] = 1i * (u1v0 - u0v1);
      j[3] = u0v0 - u1v1;
    }
    else {
      j[0] = u0v0 + u1v1;
      j[1] = -(u0v1 + u1v0);
      j[2] = 1i * (u0v1 - u1v0);
      j[3] = u1v1 - u0v0;
    }

#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FFV, {" << i1 << ", " << i2 << "}" << std::endl
              << "    " << "u1 = (" << u0 << ", " << u1 << ")" << std::endl
              << "    " << "u2 = (" << v0 << ", " << v1 << ")" << std::endl
              << "    " << "v3 = " << j << std::endl
              << "    " << "v3*c = " << j*1.0 << std::endl;
#endif
    // NOTE: No additional coupling factor present.

    evt.internal_c0(evt_idx, i3) += j[0];
    evt.internal_c1(evt_idx, i3) += j[1];
    evt.internal_c2(evt_idx, i3) += j[2];
    evt.internal_c3(evt_idx, i3) += j[3];
  }
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = p3;
}

void BG_recursion::evaluate_massive_ffv_vertex(Event_data& evt, int i1, int i2,
                                               int i3, Ptcl_num p3) const
{
  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const CVec4 u {evt.internal_c(evt_idx, i1)};
    const CVec4 v {evt.internal_c(evt_idx, i2)};

    // Cf. Sherpa/METOOLS/Vertices/FFV_LC.C
    const C u3v1 {u[3] * v[1]};
    const C u2v0 {u[2] * v[0]};
    const C u2v1 {-u[2] * v[1]};
    const C u3v0 {-u[3] * v[0]};

    const C u0v2 {u[0] * v[2]};
    const C u1v3 {u[1] * v[3]};
    const C u0v3 {u[0] * v[3]};
    const C u1v2 {u[1] * v[2]};

    CVec4 j;
    j[0] = u3v1 + u2v0 + u0v2 + u1v3;
    j[1] = u2v1 + u3v0 + u0v3 + u1v2;
    j[2] = -1i * (u2v1 - u3v0 + u0v3 - u1v2);
    j[3] = u3v1 - u2v0 + u0v2 - u1v3;

#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FFV(massive), {" << i1 << ", " << i2 << "}" << std::endl
              << "    " << "u = " << u << std::endl
              << "    " << "v = (" << v  << std::endl
              << "    " << "v3 = " << j << std::endl
              << "    " << "v3*c = " << j*1.0 << std::endl;
#endif
    // NOTE: No additional coupling factor present.

    evt.internal_c0(evt_idx, i3) += j[0];
    evt.internal_c1(evt_idx, i3) += j[1];
    evt.internal_c2(evt_idx, i3) += j[2];
    evt.internal_c3(evt_idx, i3) += j[3];
  }
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = p3;
}

void BG_recursion::evaluate_ffz_vertex(Event_data& evt, int i1, int i2,
                                       int i3) const
{
  const Helicity h1 {evt.helicity(i1)};
  const Helicity h2 {evt.helicity(i2)};
  if (h1 == h2) {
    evt.internal_ptcl(i3) = NO_PTCL;
    return;
  }

  const double charge {1};
  C coupling;
  if (h1 == Helicity::plus) {
    // right-handed current
    coupling = -1.0 * charge * stripped_g_ew_right;
  }
  else {
    // left-handed current
    const double weak_isospin {0.5};
    coupling = 1.0 * (charge * stripped_g_ew_left_1 +
                      weak_isospin * stripped_g_ew_left_2);
  }

  const int batch_size {evt.batch_size()};
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    if (evt.w(evt_idx) == 0.0)
      continue;
    const C u0 {evt.internal_c0(evt_idx, i1)};
    const C u1 {evt.internal_c1(evt_idx, i1)};
    const C v0 {evt.internal_c0(evt_idx, i2)};
    const C v1 {evt.internal_c1(evt_idx, i2)};

    // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
    const C u0v0 {u0 * v0};
    const C u1v1 {u1 * v1};
    const C u0v1 {u0 * v1};
    const C u1v0 {u1 * v0};
    CVec4 j;
    if (h1 == Helicity::plus) {
      // right-handed
      j[0] = u0v0 + u1v1;
      j[1] = u0v1 + u1v0;
      j[2] = 1i * (u1v0 - u0v1);
      j[3] = u0v0 - u1v1;
    }
    else {
      // left-handed
      j[0] = u0v0 + u1v1;
      j[1] = -(u0v1 + u1v0);
      j[2] = 1i * (u0v1 - u1v0);
      j[3] = u1v1 - u0v0;
    }

#ifdef DEBUG_BG
    std::cout << "  " << "VERTEX: FFV, {" << i1 << ", " << i2 << "}" << std::endl
              << "    " << "u1 = (" << u0 << ", " << u1 << ")" << std::endl
              << "    " << "u2 = (" << v0 << ", " << v1 << ")" << std::endl
              << "    " << "v3 = " << j << std::endl
              << "    " << "v3*c = " << j*1.0 << std::endl;
#endif
    j *= coupling;

    evt.internal_c0(evt_idx, i3) += j[0];
    evt.internal_c1(evt_idx, i3) += j[1];
    evt.internal_c2(evt_idx, i3) += j[2];
    evt.internal_c3(evt_idx, i3) += j[3];
  }
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = Z;
}

void BG_recursion::evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3,
                                     int i4) const
{
  const Ptcl_num p1 {evt.internal_ptcl(i1)};
  const Ptcl_num p2 {evt.internal_ptcl(i2)};
  const Ptcl_num p3 {evt.internal_ptcl(i3)};

  if (p1 == GLUON && p2 == GLUON && p3 == GLUON) {
    // Gluon-gluon-gluon vertex
    const int batch_size {evt.batch_size()};
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      if (evt.w(evt_idx) == 0.0)
        continue;
      CVec4 ja {evt.internal_c(evt_idx, i1)};
      CVec4 jb {evt.internal_c(evt_idx, i2)};
      CVec4 jc {evt.internal_c(evt_idx, i3)};

      CVec4 j = 2.0 * (ja * jc) * jb;
      j -= (ja * jb) * jc;
      j -= (jc * jb) * ja;
      // NOTE: No additional coupling factor present.

      evt.internal_c0(evt_idx, i4) += j[0];
      evt.internal_c1(evt_idx, i4) += j[1];
      evt.internal_c2(evt_idx, i4) += j[2];
      evt.internal_c3(evt_idx, i4) += j[3];
    }
    evt.helicity(i4) = Helicity::unset;
    evt.internal_ptcl(i4) = GLUON;
  }
}
