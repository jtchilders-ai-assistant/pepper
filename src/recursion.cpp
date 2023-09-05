#include "recursion.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "recursion_kernel.h"
#include "timing.h"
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
  Timing::register_duration("Recursion preparation - momenta",
			    prepare_momenta_duration);
  Timing::register_duration("Recursion preparation - currents",
			    prepare_currents_duration);

  Timing::register_duration("Recursion internal currents reset",
                            reset_internal_currents_duration);
  Timing::register_duration("Recursion internal particle information reset",
                            reset_internal_particle_information_duration);
  Timing::register_duration("Recursion proper", perform_duration);
  Timing::register_duration("Recursion ME reset", reset_me_duration);
  Timing::register_duration("Recursion ME update", update_me_duration);
}

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, int perm_idx) const
{
  Timer timer1;
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};
  RUN_KERNEL(prepare_momenta_kernel, evt, perm_idx, *perm.h_or_d(), *d);
  CUDA_CALL(cudaDeviceSynchronize());
  prepare_momenta_duration += timer1.elapsed();

  Timer timer2;
  RUN_KERNEL(prepare_currents_kernel, evt, perm_idx,
             should_resolve_helicity, *perm.h_or_d(), *d);
  CUDA_CALL(cudaDeviceSynchronize());
  prepare_currents_duration += timer2.elapsed();
}

void BG_recursion::reset_internal_currents(Event_data& evt)
{
  Timer currents_timer;
  RUN_KERNEL(reset_internal_currents_kernel, evt, *d);
  reset_internal_currents_duration += currents_timer.elapsed();

  Timer ptcl_timer;
  RUN_HELICITY_BLOCK_KERNEL(reset_internal_particles_kernel, evt, *d);
  reset_internal_particle_information_duration += ptcl_timer.elapsed();

  CUDA_CALL(cudaDeviceSynchronize());

  // After resetting everything to zero, there will be nothing left to re-use.
  min_row = 0;
  min_column = 0;
}

void BG_recursion::reset_internal_currents_for_qed_dependants(
    Event_data& evt, const Permutations& perm, int perm_idx)
{
  // We can re-use everything that is not directly affected by the EW
  // propagator; find where that propagator enters the recursion and adapt
  // min_row and min_column accordingly to restrict the recursion to the
  // currents that are directly affected.
  min_row = 0;
  min_column = 0;
  for (int to {0}; to < h.n - 1; ++to) {
    const int from {perm.get(perm_idx, to + 1)};
    const Ptcl_num ptcl {evt.ptcl(from)};
    if (!is_lepton(ptcl))
      continue;
    min_row = row(to, h.n);
    min_column = column(to, 0) + 1;
    break;
  }

  // Now set everything to zero which has to be recalculated.
  Timer currents_timer;
  RUN_KERNEL(reset_internal_currents_kernel, evt, *d, min_row, min_column);
  reset_internal_currents_duration += currents_timer.elapsed();

  Timer ptcl_timer;
  RUN_HELICITY_BLOCK_KERNEL(reset_internal_particles_kernel, evt, *d, min_row, min_column);
  reset_internal_particle_information_duration += ptcl_timer.elapsed();

  CUDA_CALL(cudaDeviceSynchronize());
}

void BG_recursion::perform(Event_data& evt) const
{
  Timer timer;

  RUN_KERNEL(perform_kernel, evt, *d, min_row, min_column,
             active_neutral_gauge_boson);
  CUDA_CALL(cudaDeviceSynchronize());

  perform_duration += timer.elapsed();
}

void BG_recursion::reset_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  Timer timer;

  if (hel_conf.settings().cached_summing()) {
    evt.reset_alt_me(qcd_perm_idx);
  }
  evt.reset_me(qcd_perm_idx);

  reset_me_duration += timer.elapsed();
}

void BG_recursion::update_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int qcd_perm_idx) const
{
  Timer timer;

  const int final_idx {perm.get_final()};
  const Ptcl_num pb {evt.ptcl(final_idx)};
  const double perm_sign {perm.sign(qcd_perm_idx)};

  if (hel_conf.settings().cached_summing()) {
    RUN_KERNEL(update_matrix_element_with_cached_summing_kernel, evt,
               qcd_perm_idx, perm_sign, final_idx, pb, *d);
  }
  else {
    const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                        Helicity_treatment::summed};
    RUN_KERNEL(update_matrix_element_kernel, evt, qcd_perm_idx, perm_sign,
               final_idx, pb, should_resolve_helicity, *d);
  }

  CUDA_CALL(cudaDeviceSynchronize());
  update_me_duration += timer.elapsed();
}
