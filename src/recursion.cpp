// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileContributor: Stefan Höche
// SPDX-FileContributor: Walter Giele
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "recursion.h"

#include <type_traits>
#include "recursion_plan.h"
#include "cvec4.h"
#include "event_handle.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "recursion_kernel.h"
#include "sm.h"
#include "timing.h"
#include "vec4.h"
#include "Kokkos_Core.hpp"
#include "sycl_engine/sycl_context.h"

#include <cstdlib>

using Pepper::Helicity_treatment;

#if PEPPER_HAS_NATIVE_SYCL
// Kokkos device handles (Views wrapping USM pointers) and Pepper's
// view-bundles are safe to pass to native SYCL kernels by value -- that is
// exactly how Kokkos passes them internally -- but they are not trivially
// copyable, so oneAPI's device-copyable check rejects them. Opt them in
// explicitly (user specialization of the documented customization point).
namespace sycl {
template <typename... Args>
struct is_device_copyable<Kokkos::View<Args...>> : std::true_type {};
template <>
struct is_device_copyable<Event_data<Kokkos::DefaultExecutionSpace::memory_space>>
    : std::true_type {};
template <>
struct is_device_copyable<sm_properties> : std::true_type {};
} // namespace sycl
#endif

#if PEPPER_HAS_NATIVE_SYCL
// Compile-time-N launcher for the SG16 local recursion engine. N controls
// the size of LocalRecursionState and must match evt_dev.n_ptcl; keeping the
// launch out of the kernel makes every slot bound a compile-time constant.
template <int N, typename Event_dev, typename Perm_dev>
void launch_native_local_bg(
    const Event_dev& evt_dev, int batch_size, const Fused_qed_group& group,
    int qcd_perm_idx, const Perm_dev& perm_dev, int perm_size,
    bool should_resolve_helicity, Ptcl_num active_neutral_gauge_boson,
    double perm_sign, bool cached_summing, const sm_properties& smprops_dev,
    const Plan_op* plan_ops, const std::int32_t* plan_offsets,
    int plan_n_hel_conf, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask)
{
  namespace se = pepper::sycl_engine;
  // Named aliases avoid a dependent `>>>` token sequence in the kernel call;
  // the oneAPI 2026.1 front-end misparses it inside a generic lambda.
  using event_type = std::decay_t<decltype(evt_dev)>;
  using perm_type = std::decay_t<decltype(perm_dev)>;
  // Occupancy probe inherited from mainline proposal-46: four SG16 subgroups.
  const int wg {64};
  const std::size_t n {static_cast<std::size_t>(batch_size)};
  const std::size_t n_padded {(n + wg - 1) / wg * wg};
  se::queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(n_padded), sycl::range<1>(wg)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int i {static_cast<int>(it.get_global_id(0))};
        if (i >= batch_size)
          return;
        if (plan_ops != nullptr) {
          // Plan ops carry particle ids, so the ptcl array is dead.
          fused_prepare_perform_update_local_kernel<
              N, perm_type, event_type, true>(
              evt_dev, i, group, qcd_perm_idx, perm_dev, perm_size,
              should_resolve_helicity, active_neutral_gauge_boson,
              perm_sign, cached_summing, smprops_dev, plan_ops,
              plan_offsets, plan_n_hel_conf, mom_mask, cur_mask);
        } else {
          fused_prepare_perform_update_local_kernel<N, perm_type, event_type>(
              evt_dev, i, group, qcd_perm_idx, perm_dev, perm_size,
              should_resolve_helicity, active_neutral_gauge_boson, perm_sign,
              cached_summing, smprops_dev, plan_ops, plan_offsets,
              plan_n_hel_conf, mom_mask, cur_mask);
        }
      });
}
#endif

BG_recursion::BG_recursion()
    : active_neutral_gauge_boson {
          sm_properties::getInstance().hactive_particle(Z) ? PHOTON_AND_Z
                                                           : PHOTON}
{
}

BG_recursion::~BG_recursion()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Momenta_preparation},
      prepare_momenta_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Currents_preparation},
      prepare_currents_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Internal_currents_reset},
      reset_internal_currents_duration);
  register_duration({Task::Event_generation, Task::Recursion,
                     Task::Internal_particle_information_reset},
                    reset_internal_particle_information_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Calculate_currents},
      perform_duration);
  register_duration({Task::Event_generation, Task::Recursion, Task::ME_reset},
                    reset_me_duration);
  register_duration({Task::Event_generation, Task::Recursion, Task::ME_update},
                    update_me_duration);
}

void BG_recursion::prepare(Event_handle& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, const int& perm_idx) const
{
  Kokkos::Profiling::pushRegion("BG_recursion::prepare");
  Timer timer;
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};
  
  const auto& _perm = perm.h_or_d();
  const auto& perm_size = perm.perm_size();
  const auto& smprops = sm_properties::getInstance();
  RUN_KERNEL(prepare_and_reset_kernel, evt, perm_idx, should_resolve_helicity,
             _perm, perm_size, smprops);
  // No host-side fence: the default Kokkos/SYCL queue is in-order, so
  // back-to-back kernels observe each other's writes; fencing here only
  // serializes the host against the device in the permutation hot loop.
  prepare_momenta_duration += timer.elapsed();

  timer.reset();
  prepare_currents_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

void BG_recursion::reset_internal_currents(Event_handle& evt)
{
  Kokkos::Profiling::pushRegion("BG_recursion::reset_internal_currents");
  Timer currents_timer;
  RUN_KERNEL(reset_internal_currents_kernel, evt);
  reset_internal_currents_duration += currents_timer.elapsed();

  Timer ptcl_timer;
  RUN_HELICITY_BLOCK_KERNEL(reset_internal_particles_kernel, evt);
  reset_internal_particle_information_duration += ptcl_timer.elapsed();

  // In-order queue: no host fence needed here; subsequent device work
  // observes these kernels' writes without serializing the host.
  // (This path is currently unused; kept fence-free for consistency.)

  // After resetting everything to zero, there will be nothing left to re-use.
  Kokkos::Profiling::popRegion();
}

void BG_recursion::fused_prepare_perform_update(
    Event_handle& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int qcd_perm_idx,
    const Fused_qed_group& group) const
{
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};
  const bool cached_summing {hel_conf.settings().cached_summing()};
  const auto& _perm = perm.h_or_d();
  const auto& perm_size = perm.perm_size();
  const auto& smprops = sm_properties::getInstance();
  const double perm_sign {perm.sign(qcd_perm_idx)};
  const auto& _active_neutral_gauge_boson = active_neutral_gauge_boson;

  const int batch_size {evt.h.batch_size};
  const auto& _evt = evt.device;

  // Fetch (or build) the static precomputed vertex schedule for this
  // (channel, permutation-set). Falls back to the reference kernel if
  // planning is impossible (e.g. too many helicity configurations).
  static const bool plan_disabled {std::getenv("PEPPER_DISABLE_RECURSION_PLAN") != nullptr};
  const Plan_op* plan_ops {nullptr};
  const std::int32_t* plan_offsets {nullptr};
  const std::uint64_t* mom_mask {nullptr};
  const std::uint64_t* cur_mask {nullptr};
  int plan_n_hel_conf {0};
  if (!plan_disabled) {
    std::vector<Ptcl_num> ext_ptcl (evt.h.n_ptcl);
    for (int p {0}; p < evt.h.n_ptcl; ++p)
      ext_ptcl[p] = evt.h.ptcl(p);
    const auto* store = recursion_plan_build(
        ext_ptcl, evt.h.n_ptcl, evt.h.n_internal_states, perm.n(), perm.get(),
        perm.perm_size(), active_neutral_gauge_boson, /*min_row*/0,
        /*min_column*/0);
    if (store != nullptr) {
      plan_ops = store->ops.data();
      plan_offsets = store->offsets.data();
      plan_n_hel_conf = store->n_hel_conf;
      mom_mask = store->mom_mask.data();
      cur_mask = store->cur_mask.data();
    }
  }

  static const bool local_disabled {std::getenv("PEPPER_DISABLE_LOCAL_RECURSION") != nullptr};
  // The generic Kokkos launch remains the N=7 compatibility path.  Native
  // SG16 supports the full 4..8 multiplicity range: each instantiation gets
  // its own compact LocalRecursionState, rather than paying for an N=8 array
  // on lower-multiplicity processes.
  const bool use_local {!local_disabled && evt.h.n_ptcl == 7};
  const bool use_local_native {
      !local_disabled && evt.h.n_ptcl >= 4 && evt.h.n_ptcl <= 8};

#if PEPPER_HAS_NATIVE_SYCL
  // Launch the hot local-recursion kernel as a native SYCL kernel with
  // reqd_sub_group_size(16): PVC's native XVE width gives each work-item
  // double the GRF budget of SIMD=32, which is what the register allocator
  // needs to cut the multi-KB per-thread spill of the local recursion state.
  // Falls back to the Kokkos launch when disabled or when the sub-group size
  // is unsupported at runtime.
  static const bool native_sg16_disabled {
      std::getenv("PEPPER_DISABLE_NATIVE_SG16") != nullptr};
  static const bool sg16_supported {
      pepper::sycl_engine::query_device().supports_sg16};
  if (use_local_native && !native_sg16_disabled && sg16_supported) {
    auto evt_dev = evt.device;  // non-const copies: SYCL device-copyable
    auto perm_dev = perm.h_or_d();
    auto smprops_dev = sm_properties::getInstance();
    const int nptcl {evt.h.n_ptcl};
    switch (nptcl) {
      case 4:
        launch_native_local_bg<4>(
            evt_dev, batch_size, group, qcd_perm_idx, perm_dev, perm_size,
            should_resolve_helicity, _active_neutral_gauge_boson, perm_sign,
            cached_summing, smprops_dev, plan_ops, plan_offsets,
            plan_n_hel_conf, mom_mask, cur_mask);
        break;
      case 5:
        launch_native_local_bg<5>(
            evt_dev, batch_size, group, qcd_perm_idx, perm_dev, perm_size,
            should_resolve_helicity, _active_neutral_gauge_boson, perm_sign,
            cached_summing, smprops_dev, plan_ops, plan_offsets,
            plan_n_hel_conf, mom_mask, cur_mask);
        break;
      case 6:
        launch_native_local_bg<6>(
            evt_dev, batch_size, group, qcd_perm_idx, perm_dev, perm_size,
            should_resolve_helicity, _active_neutral_gauge_boson, perm_sign,
            cached_summing, smprops_dev, plan_ops, plan_offsets,
            plan_n_hel_conf, mom_mask, cur_mask);
        break;
      case 7:
        launch_native_local_bg<7>(
            evt_dev, batch_size, group, qcd_perm_idx, perm_dev, perm_size,
            should_resolve_helicity, _active_neutral_gauge_boson, perm_sign,
            cached_summing, smprops_dev, plan_ops, plan_offsets,
            plan_n_hel_conf, mom_mask, cur_mask);
        break;
      case 8:
        launch_native_local_bg<8>(
            evt_dev, batch_size, group, qcd_perm_idx, perm_dev, perm_size,
            should_resolve_helicity, _active_neutral_gauge_boson, perm_sign,
            cached_summing, smprops_dev, plan_ops, plan_offsets,
            plan_n_hel_conf, mom_mask, cur_mask);
        break;
      default:
        break;  // guarded by use_local_native
    }
    return;
  }
#endif

  Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(0, batch_size);
  Kokkos::parallel_for(
      "fused_prepare_perform_update_kernel", policy,
      [=](const int& i) {
        if (use_local) {
          if (plan_ops != nullptr) {
            // DROP_PTCL instantiation: ptcl array compiled out (finding-191).
            fused_prepare_perform_update_local_kernel<7, std::decay_t<decltype(_perm)>, std::decay_t<decltype(_evt)>, true>(
                _evt, i, group, qcd_perm_idx, _perm, perm_size,
                should_resolve_helicity,
                _active_neutral_gauge_boson, perm_sign,
                cached_summing, smprops,
                plan_ops, plan_offsets, plan_n_hel_conf, mom_mask, cur_mask);
          } else {
            fused_prepare_perform_update_local_kernel<7>(
                _evt, i, group, qcd_perm_idx, _perm, perm_size,
                should_resolve_helicity,
                _active_neutral_gauge_boson, perm_sign,
                cached_summing, smprops,
                plan_ops, plan_offsets, plan_n_hel_conf, mom_mask, cur_mask);
          }
        } else {
          fused_prepare_perform_update_kernel(
              _evt, i, group, qcd_perm_idx, _perm, perm_size,
              should_resolve_helicity,
              _active_neutral_gauge_boson, perm_sign,
              cached_summing, smprops,
              plan_ops, plan_offsets, plan_n_hel_conf, mom_mask, cur_mask);
        }
      });
}

void BG_recursion::perform(Event_handle& evt) const
{
  Timer timer;
  const auto& smprops = sm_properties::getInstance();
  const auto& _active_neutral_gauge_boson = active_neutral_gauge_boson;
  RUN_KERNEL(perform_kernel, evt, _active_neutral_gauge_boson, smprops);
  // In-order queue: no host fence needed in the hot loop.

  perform_duration += timer.elapsed();
}

void BG_recursion::reset_matrix_elements(
    Event_handle& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  Kokkos::Profiling::pushRegion(__func__);
  Timer timer;

  // me slots are overwritten by the first QED permutation of each QCD slot
  // (proposal-110), so no pre-zeroing kernel is launched here; the
  // reset_me/reset_me_pair kernels and their Event_handle methods were removed.
  (void) evt;
  (void) hel_conf;
  (void) qcd_perm_idx;

  reset_me_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

void BG_recursion::update_matrix_elements(
    Event_handle& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int perm_idx, int qcd_perm_idx) const
{
  Kokkos::Profiling::pushRegion("BG_recursion::update_matrix_elements");
  Timer timer;

  const int final_idx {perm.get_final(perm_idx)};
  const Ptcl_num pb {evt.h.ptcl(final_idx)};
  const double perm_sign {perm.sign(qcd_perm_idx)};
  const auto& smprops = sm_properties::getInstance();
  if (hel_conf.settings().cached_summing()) {
    RUN_KERNEL(update_matrix_element_with_cached_summing_kernel, evt,
               qcd_perm_idx, perm_sign, final_idx, pb, smprops);
  }
  else {
    const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                        Helicity_treatment::summed};
    RUN_KERNEL(update_matrix_element_kernel, evt, qcd_perm_idx, perm_sign,
               final_idx, pb, should_resolve_helicity, smprops);
  }

  // In-order queue: no host fence needed in the hot loop.
  update_me_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}
