#include "recursion.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "recursion_kernel.h"
#include "vec4.h"

BG_recursion::BG_recursion(int n_ptcl, const SM_parameters& sm)
    : h {n_ptcl, sm.ew.g_right() / sm.ew.g(), sm.ew.g_left_1() / sm.ew.g(),
         sm.ew.g_left_2() / sm.ew.g()}
{
#if CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(detail::BG_recursion_data)));
  CUDA_CALL(cudaMemcpy(d, &h, sizeof(detail::BG_recursion_data),
                       cudaMemcpyHostToDevice));
#else
  d = &h;
#endif
}

BG_recursion::~BG_recursion()
{
  CUDA_CALL(cudaFree(d));
  VERBOSE("Prepare duration: ", prepare_duration.count() * 1e-6, " s");
  VERBOSE("Reset internal currents duration: ", reset_internal_currents_duration.count() * 1e-6, " s");
  VERBOSE("Reset internal particle information duration: ", reset_internal_particle_information_duration.count() * 1e-6, " s");
  VERBOSE("Perform duration: ", perform_duration.count() * 1e-6, " s");
  VERBOSE("Reset ME duration: ", reset_me_duration.count() * 1e-6, " s");
  VERBOSE("Update ME duration: ", update_me_duration.count() * 1e-6, " s");
}

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, int perm_idx) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only.
  for (int to {0}; to < h.n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    RUN_KERNEL(copy_external_momenta_kernel, evt, from, to);
  }

  CUDA_CALL(cudaDeviceSynchronize());

  // Calculate internal momenta sums.
  for (int diag {0}, from2 {1}, to {h.n - 1}; diag < h.n - 2; ++diag) {
    // diag gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < h.n - 2 - diag; from1++, from2++, to++) {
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
  for (int to {0}; to < h.n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    const Ptcl_num ptcl {evt.ptcl(from)};
    const Helicity hel {hel_conf.helicity(from)};
    evt.helicity(to) = hel;
    Helicity h_for_access {hel};
    if (!should_resolve_helicity) {
      // To access currents with sampled helicities, we need to use unset.
      h_for_access = Helicity::unset;
    }
    RUN_KERNEL(copy_external_helicity_states_kernel, evt, ptcl, from, to, h_for_access);
    evt.internal_ptcl(to) = ptcl;
  }

  CUDA_CALL(cudaDeviceSynchronize());
  evt.push_internal_particles_to_device();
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

  for (int to {h.n - 1}; to < h.n * (h.n - 1) / 2; ++to) {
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
  for (int to {0}; to < h.n - 1; ++to) {
    const Ptcl_num ptcl {evt.internal_ptcl(to)};
    if (!is_lepton(ptcl))
      continue;
    min_row = row(to, h.n);
    min_column = column(to, 0) + 1;
    break;
  }

  reset_internal_particle_information(evt);


  // Now set everything to zero which has to be recalculated.

  // Iterate diagonals of the current matrix.
  for (int m {1}; m < h.n; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < h.n - m - 1; k++) {
      if (is_readonly(m, k, h.n, min_row, min_column))
        continue;
      const int current {index(k, k + m, h.n)};
      RUN_KERNEL(reset_internal_currents_kernel, evt, current);
    }

  }
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  reset_internal_currents_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void BG_recursion::reset_internal_particle_information(Event_data& evt)
{
  evt.pull_internal_particles_from_device();
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int m {1}; m < h.n; m++) {
    for (int k {0}; k < h.n - m - 1; k++) {
      if (is_readonly(m, k, h.n, min_row, min_column))
        continue;
      const int current {index(k, k + m, h.n)};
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

  RUN_KERNEL(perform_kernel, evt, *d, min_row, min_column,
             active_neutral_gauge_boson);
  CUDA_CALL(cudaDeviceSynchronize());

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

  // TODO: There should be no need to do this, instead we can calculate the
  // final helicity within the kernel, i.e. on device.
  evt.pull_helicities_from_device();

  const int last_idx {h.n * (h.n - 1) / 2 - 1};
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
