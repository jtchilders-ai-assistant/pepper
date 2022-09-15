#include "recursion.h"
#include "recursion_kernel.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "vec4.h"

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, int perm_idx) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    RUN_KERNEL(copy_external_momenta_kernel, evt, from, to);
  }

  CUDA_CALL(cudaDeviceSynchronize());

  // Calculate internal momenta sums.
  for (int d {0}, from2 {1}, to {n - 1}; d < n - 2; ++d) {
    // d gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < n - 2 - d; from1++, from2++, to++) {
      RUN_KERNEL(calculate_internal_momenta_sums_kernel, evt, from1, from2, to);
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
    RUN_KERNEL(copy_external_helicity_states_kernel, evt, ptcl, from, to, h_for_access);
    evt.internal_ptcl(to) = ptcl;
  }

  CUDA_CALL(cudaDeviceSynchronize());
  evt.push_helicities_to_device();

  const auto t1 = std::chrono::high_resolution_clock::now();
  prepare_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::reset_internal_currents(Event_data& evt)
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  // After resetting everything to zero, there will be nothing left to re-use.
  min_row = 0;
  min_column = 0;

  reset_internal_particle_information(evt);

  for (int to {n - 1}; to < n * (n - 1) / 2; ++to) {
    RUN_KERNEL(reset_internal_currents_kernel, evt, to);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  const auto t1 = std::chrono::high_resolution_clock::now();
  reset_internal_currents_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::reset_internal_currents_for_qed_dependants(Event_data& evt)
{
  const auto t0 = std::chrono::high_resolution_clock::now();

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

  reset_internal_particle_information(evt);


  // Now set everything to zero which has to be recalculated.

  // Iterate diagonals of the current matrix.
  for (int m {1}; m < n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {
      if (is_readonly(m, k))
        continue;
      const int current {index(k, k + m)};
      RUN_KERNEL(reset_internal_currents_kernel, evt, current);
    }

  }
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  reset_internal_currents_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

inline std::vector<int> diagonal_indizes(int k, int l)
{
  std::vector<int> v;
  v.push_back(k);
  for (int i(1); i <= l - k; ++i)
    v.push_back(k + i);
  return v;
}

void BG_recursion::reset_internal_particle_information(Event_data& evt)
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int m {1}; m < n; m++) {
    for (int k {0}; k < n - m - 1; k++) {
      if (is_readonly(m, k))
        continue;
      const int current {index(k, k + m)};
      evt.internal_ptcl(current) = NO_PTCL;
    }
  }
  evt.push_internal_particles_to_device();
  const auto t1 = std::chrono::high_resolution_clock::now();
  reset_internal_particle_information_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}


void BG_recursion::perform(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  // Iterate diagonals of the current matrix.
  for (int m {1}; m < n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < n - m - 1; k++) {

      // Ignore currents that should be left intact.
      if (is_readonly(m, k))
        continue;

      const int current {index(k, k + m)};

      // Iterate possible three vertices.
      for (int i {k}; i < k + m; i++) {
        evaluate_3_vertex(evt, index(k, i), index(i + 1, k + m), current);
        CUDA_CALL(cudaDeviceSynchronize());

        // Iterate possible four vertices.
        for (int j {i + 1}; j < k + m; j++) {
          evaluate_4_vertex(evt, index(k, i), index(i + 1, j),
                            index(j + 1, k + m), current);
          CUDA_CALL(cudaDeviceSynchronize());
        }
      }

      // TODO: Pushing those each time is obviously terrible, can this be done
      // differently?
      evt.push_internal_particles_to_device();
      evt.push_helicities_to_device();
      
      if (evt.internal_ptcl(current) == NO_PTCL)
        continue;
      if (m < n - 2)
        evaluate_propagator(evt, current);

      CUDA_CALL(cudaDeviceSynchronize());

    }
  }

  const auto t1 = std::chrono::high_resolution_clock::now();
  perform_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::reset_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  if (hel_conf.settings().cached_summing()) {
    evt.reset_alt_me(qcd_perm_idx);
  }
  evt.reset_me(qcd_perm_idx);

  const auto t1 = std::chrono::high_resolution_clock::now();
  reset_me_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::update_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int qcd_perm_idx) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  const int last_idx {n * (n - 1) / 2 - 1};
  const int final_idx {perm.get_final()};
  const Ptcl_num pb {evt.ptcl(final_idx)};
  const double perm_sign {perm.sign(qcd_perm_idx)};
  const Helicity last_h {evt.helicity(last_idx)};
  if (hel_conf.settings().cached_summing()) {
    RUN_KERNEL(update_matrix_element_with_cached_summing_kernel, evt,
               qcd_perm_idx, perm_sign, last_idx, final_idx, pb, last_h);
    return;
  }
  const Helicity final_h {hel_conf.helicity(final_idx)};
  Helicity h_for_access {Helicity::unset};
  if (hel_conf.settings().treatment == Helicity_treatment::summed) {
    h_for_access = final_h;
  }
  RUN_KERNEL(update_matrix_element_kernel, evt, qcd_perm_idx, perm_sign,
             last_idx, final_idx, pb, last_h, final_h, h_for_access);

  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  update_me_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::evaluate_propagator(Event_data& evt, int i1) const
{
  const Ptcl_num p {evt.internal_ptcl(i1)};
  const double m {mass(p)};
  if (m == 0.0) {
    if (is_boson(p)) {
      RUN_KERNEL(evaluate_massless_boson_propagator_kernel, evt, i1);
    }
    else {
      RUN_KERNEL(evaluate_massless_quark_propagator_kernel, evt, i1, p);
    }
  }
  else {
    const double width {WIDTHS[std::abs(p)]};
    const C complex_mass2 {m * m, -m * width};
    if (is_boson(p)) {
      RUN_KERNEL(evaluate_massive_boson_propagator_kernel, evt, i1, complex_mass2);
    }
    else {
      RUN_KERNEL(evaluate_massive_quark_propagator_kernel, evt, i1, p, complex_mass2);
    }
  }
}

void BG_recursion::evaluate_3_vertex(Event_data& evt, int i1, int i2,
                                     int i3) const
{
  Ptcl_num p1 {evt.internal_ptcl(i1)};
  Ptcl_num p2 {evt.internal_ptcl(i2)};

  if (p1 == GLUON && p2 == GLUON) {
    RUN_KERNEL(evaluate_ggg_vertex_kernel, evt, i1, i2, i3);
    evt.helicity(i3) = Helicity::unset;
    evt.internal_ptcl(i3) = GLUON;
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
  }
  else {
    if (p2 == PHOTON) {
      // TODO: Should we not multiply by charge(p1) here, to take into account
      // the opposite charge of antiparticles? But then the result is not
      // correct anymore.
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
}

void BG_recursion::evaluate_massless_qgq_vertex(Event_data& evt, int i1, int i2,
                                                int i3, Ptcl_num p,
                                                const C& coupling) const
{
  RUN_KERNEL(evaluate_massless_qgq_vertex_kernel, evt, i1, i2, i3, p, coupling);
  evt.helicity(i3) = evt.helicity(i1);
  evt.internal_ptcl(i3) = p;
}

void BG_recursion::evaluate_massive_qgq_vertex(Event_data& evt, int i1, int i2,
                                               int i3, Ptcl_num p,
                                               const C& coupling) const
{
  RUN_KERNEL(evaluate_massive_qgq_vertex_kernel, evt, i1, i2, i3, p, coupling);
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
  RUN_KERNEL(evaluate_fzf_vertex_kernel, evt, i1, i2, i3, p, coupling);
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
  RUN_KERNEL(evaluate_massless_ffv_vertex_kernel, evt, i1, i2, i3);
  evt.helicity(i3) = Helicity::unset;
  evt.internal_ptcl(i3) = p3;
}

void BG_recursion::evaluate_massive_ffv_vertex(Event_data& evt, int i1, int i2,
                                               int i3, Ptcl_num p3) const
{
  RUN_KERNEL(evaluate_massive_ffv_vertex_kernel, evt, i1, i2, i3);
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

  RUN_KERNEL(evaluate_ffz_vertex_kernel, evt, i1, i2, i3, coupling);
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
    RUN_KERNEL(evaluate_gggg_vertex_kernel, evt, i1, i2, i3, i4);
    evt.helicity(i4) = Helicity::unset;
    evt.internal_ptcl(i4) = GLUON;
  }
}
