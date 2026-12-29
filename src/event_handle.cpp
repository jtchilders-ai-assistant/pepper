// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// Copyright (C) 2023-2025 The Pepper Collaboration
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_handle.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include "timing.h"
#include "sycl_engine/sycl_small_kernels.h"

#include <array>
#include <iomanip>

using Pepper::Helicity_treatment;

// Event_handle::Event_handle(const Event_handle& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
// }

// Event_handle& Event_handle::operator=(const Event_handle& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
//   return *this;
// }

Event_handle::Event_handle(const Process& proc_group,
                       const Helicity_settings& hel_settings,
                       long _batch_size,
                       int n_phase_space_random_numbers)
{
  h.batch_size = _batch_size;
  h.n_phase_space_random_numbers = n_phase_space_random_numbers;
  h.n_active_helicities() = proc_group.max_n_active_helicities();
  if (hel_settings.treatment == Helicity_treatment::sampled) {
    h.n_helicity_blocks = (_batch_size - 1) / HELICITY_BLOCK_SIZE + 1;
  }
  else {
    h.n_helicity_blocks = 1;
  }
  h.n_ptcl = proc_group.n_ptcl();
  h.n_perm = proc_group.max_n_perm_qcd();

  detail::configure_internal_state_count(
      h, proc_group.n_lepton_antilepton_pairs());
  h.n_external_states = h.n_ptcl;

  detail::configure_helicity_state_counts(h, hel_settings.treatment);

  detail::configure_matrix_element_counts(h, hel_settings);

  // takes care of RNG, X12, Momenta, Currents, ME-real/imag
  detail::configure_storage(h, hel_settings.treatment);

  detail::configure_particle_and_helicity_storage(h, hel_settings.treatment);
  detail::configure_weight_and_me2_storage(h);
  detail::configure_scale_storage(h);
  detail::configure_coupling_storage(h);
  detail::configure_xfx12_storage(h);
  detail::configure_flavour_channel_storage(h);
  detail::configure_active_lc_configuration_storage(h);

  device = h;
}

Event_handle::~Event_handle()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Output, Task::Filter_nonzero_events},
      filter_nonzero_events_duration);
  register_duration(
      {Task::Event_generation, Task::Output, Task::Pull_nonzero_events},
      pull_nonzero_events_duration);
}

void Event_handle::pull_nonzero_events_from_device() {
  Kokkos::Profiling::pushRegion(__func__);
  Timer timer;

  // 1. count number of non-zero MEs
  int num_nonzero = n_nonzero();

  // Alias for default execution space layout
  using ExecSpaceLayout = Kokkos::DefaultExecutionSpace::array_layout;

  // Type aliases for views
  using View1D_Double = Kokkos::View<double*, ExecSpaceLayout>;
  using View1D_Int    = Kokkos::View<int*, ExecSpaceLayout>;
  using View2D_Double = Kokkos::View<double**, ExecSpaceLayout>;

  // 2. Create device-side 1D buffers sized to the number of non-zero matrix elements (MEs)
  View1D_Double d_buffer_me2(Kokkos::ViewAllocateWithoutInitializing("buffer_me2"), num_nonzero);
  View1D_Double d_buffer_mu2(Kokkos::ViewAllocateWithoutInitializing("buffer_mu2"), num_nonzero);
  View1D_Double d_buffer_w(Kokkos::ViewAllocateWithoutInitializing("buffer_w"), num_nonzero);
  View1D_Double d_buffer_ps_w(Kokkos::ViewAllocateWithoutInitializing("buffer_psw"), num_nonzero);
  View1D_Double d_buffer_alpha_s(Kokkos::ViewAllocateWithoutInitializing("buffer_alpha_s"), num_nonzero);
  View1D_Double d_buffer_ps_bias(Kokkos::ViewAllocateWithoutInitializing("buffer_ps_bias"), num_nonzero);
  View1D_Int d_buffer_active_lc_conf_idx(Kokkos::ViewAllocateWithoutInitializing("buffer_active_lc_conf_idx"), num_nonzero);
  View1D_Int d_buffer_flav_channels(Kokkos::ViewAllocateWithoutInitializing("buffer_flav_channels"), num_nonzero);

  // 2D buffers for particle four-momentum components
  View2D_Double d_buffer_e(Kokkos::ViewAllocateWithoutInitializing("buffer_e"), num_nonzero, h.e.extent(1));
  View2D_Double d_buffer_px(Kokkos::ViewAllocateWithoutInitializing("buffer_px"), num_nonzero, h.px.extent(1));
  View2D_Double d_buffer_py(Kokkos::ViewAllocateWithoutInitializing("buffer_py"), num_nonzero, h.py.extent(1));
  View2D_Double d_buffer_pz(Kokkos::ViewAllocateWithoutInitializing("buffer_pz"), num_nonzero, h.pz.extent(1));  

  // 3. loop over all events, only copy non-zero into device buffer
  // counter for inside parallel reduce
  Kokkos::View<int> counter("counter");
  int num_elements = 0;
  const auto& devdata = device;
  // shared counter that returns sum
  Kokkos::parallel_reduce("copy_nonzero_events_on_device",devdata.w.extent(0), [=](const int& i, int& sum) {
    if (devdata.w(i) != 0.0) {
      // non-zero index is same for all threads
      unsigned int idx = Kokkos::atomic_fetch_add(&counter(),1);
      if(idx<d_buffer_w.extent(0)) { // just a sanity check
        d_buffer_w(idx) = devdata.w(i);
	d_buffer_ps_w(idx) = devdata.ps_w(i);
        d_buffer_me2(idx) = devdata.me2(i);
        d_buffer_mu2(idx) = devdata.mu2(i);
        d_buffer_alpha_s(idx) = devdata.alpha_s(i);
	d_buffer_ps_bias(idx) = devdata.ps_bias(i);
        d_buffer_active_lc_conf_idx(idx) = devdata.active_lc_conf_idx(i);
        d_buffer_flav_channels(idx) = devdata.flav_channels(i);
        for(unsigned int j=0;j<d_buffer_e.extent(1);++j){
          d_buffer_e(idx,j)  = devdata.e(i,j);
          d_buffer_px(idx,j) = devdata.px(i,j);
          d_buffer_py(idx,j) = devdata.py(i,j);
          d_buffer_pz(idx,j) = devdata.pz(i,j);
        }

      }
      sum++;
    }
  }, num_elements);

  filter_nonzero_events_duration += timer.elapsed();
  timer.reset();

#if PEPPER_HAS_NATIVE_SYCL
  // On an out-of-order queue, make the compaction writes visible before the
  // direct device-to-host copies below. This is a no-op on the in-order
  // Kokkos/standalone queues used by the native engine.
  pepper::sycl_engine::fence();
#endif

  // 4. create a subview of the host-side objects and copy the device-side buffers into them
  // const auto h_me2 = Kokkos::subview(h.me2,Kokkos::make_pair(0,num_nonzero));
  // Kokkos::deep_copy(h_me2,d_buffer_me2);
  copy_buffer_1d<double>(d_buffer_me2,h.me2,num_nonzero);
  copy_buffer_1d<double>(d_buffer_mu2,h.mu2,num_nonzero);
  copy_buffer_1d<double>(d_buffer_w,h.w,num_nonzero);
  copy_buffer_1d<double>(d_buffer_ps_w,h.ps_w,num_nonzero);
  copy_buffer_1d<double>(d_buffer_alpha_s,h.alpha_s,num_nonzero);
  copy_buffer_1d<double>(d_buffer_ps_bias,h.ps_bias,num_nonzero);
  copy_buffer_1d<int>(d_buffer_active_lc_conf_idx,h.active_lc_conf_idx,num_nonzero);
  copy_buffer_1d<int>(d_buffer_flav_channels,h.flav_channels,num_nonzero);

  copy_buffer_2d<double>(d_buffer_e, h.e, num_nonzero);
  copy_buffer_2d<double>(d_buffer_px,h.px,num_nonzero);
  copy_buffer_2d<double>(d_buffer_py,h.py,num_nonzero);
  copy_buffer_2d<double>(d_buffer_pz,h.pz,num_nonzero);

#if PEPPER_HAS_NATIVE_SYCL
  // All copies above are enqueued on the shared in-order queue; a single
  // wait drains them together instead of one blocking wait per 1-D/2-D view.
  pepper::sycl_engine::queue().wait_and_throw();
#endif

  pull_nonzero_events_duration += timer.elapsed();

  Kokkos::Profiling::popRegion();
}

template<typename T,typename buffer_type,typename host_type>
void Event_handle::copy_buffer_2d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const{
  // dev_buffer: this is the buffer where non-zero values have been copied
  // host_obj: this is the original host-side event data object

#if PEPPER_HAS_NATIVE_SYCL
  // Both views use DefaultExecutionSpace::array_layout (LayoutLeft on SYCL),
  // so each particle column is a contiguous run of extent(0) elements.
  // Copy only the num_nonzero rows of each column directly into the host
  // view; no temporary host allocation and no second host-side deep_copy.
  // The caller drains the in-order queue once after all copies.
  const std::size_t rows {static_cast<std::size_t>(num_nonzero)};
  const std::size_t cols {dev_buffer.extent(1)};
  auto& q = pepper::sycl_engine::queue();
  for (std::size_t j {0}; j < cols; ++j) {
    q.memcpy(host_obj.data() + j * host_obj.stride(1),
             dev_buffer.data() + j * dev_buffer.stride(1),
             rows * sizeof(T));
  }
#else
  // make subview of the host-side object in to which the reduced device side buffer will be copied
  const auto reduced_host = Kokkos::subview(host_obj,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
  // create a host-side memory-space compatible view to which the device-side buffer will be copied
  Kokkos::View<T**,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp("host_buffer_copy",dev_buffer.extent(0),dev_buffer.extent(1));
  // copy the device buffer to the host-side memory-space compatible view
  Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp,  dev_buffer);
  // copy on the host-side which maps the memory counting properly
  Kokkos::deep_copy(reduced_host,  tmp);
#endif
}

template<typename T, typename buffer_type,typename host_type>
void Event_handle::copy_buffer_1d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const{
  // dev_buffer: this is the buffer where non-zero values have been copied
  // host_obj: this is the original host-side event data object

#if PEPPER_HAS_NATIVE_SYCL
  // 1D views are contiguous; copy the first num_nonzero elements directly.
  // Enqueue only; pull_nonzero_events_from_device() drains the in-order
  // queue once after all 1D/2D copies.
  pepper::sycl_engine::queue().memcpy(host_obj.data(), dev_buffer.data(),
      static_cast<std::size_t>(num_nonzero) * sizeof(T));
#else
  // make subview of the host-side object in to which the reduced device side buffer will be copied
  const auto reduced_host = Kokkos::subview(host_obj,Kokkos::make_pair(0,num_nonzero));
  // create a host-side memory-space compatible view to which the device-side buffer will be copied
  Kokkos::View<T*,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp("host_buffer_copy",dev_buffer.extent(0));
  // copy the device buffer to the host-side memory-space compatible view
  Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp,  dev_buffer);
  // copy on the host-side which maps the memory counting properly
  Kokkos::deep_copy(reduced_host,  tmp);
#endif
}

void Event_handle::xs_sum_xs2_sum_n_nonzero(double& sum, double& sum2,
                                             int& n_nonzero) const
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::fused_weight_sums(
      devdata.w.data(), static_cast<std::size_t>(devdata.w.extent(0)),
      sum, sum2, n_nonzero);
  return;
#else
  // Single kernel + single device->host copy for the three reductions.
  // Atomic accumulation order is non-deterministic but the tolerance gate
  // (1e-12 relative) is far above double roundoff for ~1024-event batches.
  Kokkos::View<double[3]> d("xs_sums_fused");
  Kokkos::deep_copy(d, 0.0);
  const int n = static_cast<int>(devdata.w.extent(0));
  Kokkos::parallel_for(
      "xs_sums_fused", Kokkos::RangePolicy<>(0, n),
      [=](const int i) {
        const double w = devdata.w(i);
        if (w != 0.0) {
          Kokkos::atomic_add(&d(0), w);
          Kokkos::atomic_add(&d(1), w * w);
          Kokkos::atomic_add(&d(2), 1.0);
        }
      });
  Kokkos::View<double[3], Kokkos::HostSpace> h("xs_sums_fused_host");
  Kokkos::deep_copy(h, d);
  sum = h(0);
  sum2 = h(1);
  n_nonzero = static_cast<int>(h(2));
#endif
}

double Event_handle::xs_sum() const
{
  double sum {0.0};
  const auto& devdata = device;
  Kokkos::parallel_reduce(
      __func__, devdata.w.extent(0),
      [=](const int& i, double& local_sum) {
        local_sum += devdata.w(i);
      },
      sum);
  return sum;
}

double Event_handle::xs2_sum() const
{
  double sum {0.0};
  const auto& devdata = device;
  Kokkos::parallel_reduce(
      __func__, devdata.w.extent(0),
      [=](const int& i, double& local_sum) {
        local_sum += devdata.w(i) * devdata.w(i);
      },
      sum);
  return sum;
}

int Event_handle::n_nonzero() const
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  return pepper::sycl_engine::count_nonzero(
      devdata.w.data(), static_cast<std::size_t>(devdata.w.extent(0)));
#else
  int num_nonzero = 0;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), [=](const int& evt_idx, int& sum) {
    if(devdata.w(evt_idx) != 0) sum++;
  },num_nonzero);
  return num_nonzero;
#endif
}

int Event_handle::n_nan() const
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  return pepper::sycl_engine::count_nan(
      devdata.w.data(), devdata.me2.data(),
      static_cast<std::size_t>(devdata.w.extent(0)));
#else
  int num_nan = 0;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), [=](const int& evt_idx, int& sum) {
    if(std::isnan(devdata.w(evt_idx)*devdata.me2(evt_idx))) sum++;
  },num_nan);
  return num_nan;
#endif
}

int Event_handle::n_negative() const
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  return pepper::sycl_engine::count_negative(
      devdata.w.data(), devdata.me2.data(),
      static_cast<std::size_t>(devdata.w.extent(0)));
#else
  int num_negative = 0;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), [=](const int& evt_idx, int& sum) {
    if(devdata.w(evt_idx)*devdata.me2(evt_idx) < 0) sum++;
  },num_negative);
  return num_negative;
#endif
}

void Event_handle::reset_weights()
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::reset_weights(
      devdata.w.data(), static_cast<std::size_t>(devdata.w.extent(0)));
  return;
#else
  Kokkos::parallel_for(__func__,device.w.extent(0),[=](const int& evt_idx){
    devdata.w(evt_idx) = 1.0;
  });
#endif
}

void Event_handle::apply_weight_prefactor(double fac)
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::apply_weight_prefactor(
      devdata.w.data(), static_cast<std::size_t>(devdata.w.extent(0)), fac);
  return;
#else
  Kokkos::parallel_for(__func__,device.w.extent(0),[=](const int& evt_idx){
    devdata.w(evt_idx) *= fac;
  });
#endif
}

void Event_handle::reset_phase_space_weights()
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::reset_phase_space_weights(
      devdata.ps_w.data(), static_cast<std::size_t>(devdata.ps_w.extent(0)));
  return;
#else
  Kokkos::parallel_for(
      __func__, device.ps_w.extent(0),
      [=](const int& evt_idx) { devdata.ps_w(evt_idx) = 1.0; });
#endif
}

void Event_handle::reset_weights_and_phase_space_weights()
{
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::reset_weights_and_phase_space(
      device.w.data(), device.ps_w.data(),
      static_cast<std::size_t>(device.w.extent(0)));
#else
  reset_weights();
  reset_phase_space_weights();
#endif
}

void Event_handle::multiply_weights_by_phase_space_weights()
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::multiply_weights_by_phase_space_weights(
      devdata.w.data(), devdata.ps_w.data(),
      static_cast<std::size_t>(devdata.w.extent(0)));
  return;
#else
  Kokkos::parallel_for(
      __func__, device.w.extent(0), [=](const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.ps_w(evt_idx);
      });
#endif
}

void Event_handle::apply_me2_prefactor(double fac)
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::apply_me2_prefactor(
      devdata.me2.data(), static_cast<std::size_t>(devdata.me2.extent(0)), fac);
  return;
#else
  Kokkos::parallel_for(
      __func__, device.me2.extent(0),
      [=](const int& evt_idx) { devdata.me2(evt_idx) *= fac; });
#endif
}

void Event_handle::multiply_weights_by_me2()
{
  const auto& devdata = device;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::multiply_weights_by_me2(
      devdata.w.data(), devdata.me2.data(),
      static_cast<std::size_t>(devdata.w.extent(0)));
  return;
#else
  Kokkos::parallel_for(
      __func__, device.w.extent(0), [=](const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.me2(evt_idx);
      });
#endif
}

void Event_handle::multiply_weights_by_phase_space_weights_and_me2()
{
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::multiply_weights_by_phase_space_weights_and_me2(
      device.w.data(), device.ps_w.data(), device.me2.data(),
      static_cast<std::size_t>(device.w.extent(0)));
  return;
#else
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.w.extent(0), [=](const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.ps_w(evt_idx) * devdata.me2(evt_idx);
      });
#endif
}

void Event_handle::debug_w(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Weight for evt ", evt + 1, "/", h.batch_size, " = ", h.w(evt));
}

void Event_handle::debug_ps_w(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Phasespace weight for evt ", evt + 1, "/", h.batch_size, " = ", h.ps_w(evt));
}

void Event_handle::debug_me2(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("ME2 for evt ", evt + 1, "/", h.batch_size, " = ", h.me2(evt));
}

void Event_handle::debug_r(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Random numbers for evt ", evt + 1, "/", h.batch_size, ':');
  for (int i {0}; i < h.n_phase_space_random_numbers; ++i) {
    DEBUG("p #", i, " = ", h.r_phase_space(evt, i));
  }
  for (int i {0}; i < h.n_helicity_blocks; ++i) {
    DEBUG("h #", i, " = ", h.r_hel(i));
  }
}

void Event_handle::debug_p(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("External momenta for evt ", evt + 1, "/", h.batch_size, ':');
  for (int ptcl {0}; ptcl < h.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", h.p(evt, ptcl), ", m = ", h.p(evt, ptcl).signed_abs());
  }
}

void Event_handle::debug_c(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  if (h.n_external_helicity_states == h.n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    DEBUG("External currents for evt ", evt + 1, "/", h.batch_size, ':');
    for (int p {0}; p < h.n_ptcl; ++p) {
      CVec4 current {h.c(evt, p, Helicity::unset)};
      DEBUG("j #", p, " (", std::setw(2), h.ptcl(p), ") = ", current);
    }
  }
  else {
    // For each particle, several helicities have been stored. This means that
    // we are dealing with a full set of precalculated external states intended
    // for helicity summing.
    for (int hel {0}; hel < 2; ++hel) {
      DEBUG("External currents for evt ", evt + 1, "/", h.batch_size,
            ", helicity=", hel, ':');
      for (int p {0}; p < h.n_ptcl; ++p) {
        CVec4 current {h.c(evt, p, static_cast<Helicity>(hel))};
        DEBUG("j #", p, " (", std::setw(2), h.ptcl(p), ") = ", current);
      }
    }
  }
}

void Event_handle::debug_internal_c(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", h.batch_size, ':');
  const int block {evt / HELICITY_BLOCK_SIZE};
  pull_currents_from_device();
  for (int c {0}; c < h.n_internal_states; ++c) {
    CVec4 current {h.internal_c(evt, c)};
    DEBUG("j #", c, " (", std::setw(2), h.internal_ptcl(block, c), ' ',
          h.internal_helicity(block, c), ") = ", current);
  }
}

void Event_handle::debug_me(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Matrix elements:");
  for (int p {0}; p < h.n_perm; ++p) {
    C me {h.me_real(evt, p), h.me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
}

std::ostream& operator<<(std::ostream& os, const Event_handle& evt)
{
  os << "{\n";
  os << "  batch_size: " << evt.h.batch_size << '\n';
  os << "  n_helicity_blocks: " << evt.h.n_helicity_blocks << '\n';
  os << "  n_active_helicities: " << evt.h.n_active_helicities() << '\n';
  os << "  n_ptcl: " << evt.h.n_ptcl << '\n';
  os << "  n_perm: " << evt.h.n_perm << '\n';
  os << "  n_internal_states: " << evt.h.n_internal_states << '\n';
  os << "  n_external_states: " << evt.h.n_external_states << '\n';
  os << "  n_external_helicity_states: " << evt.h.n_external_helicity_states << '\n';
  os << "  n_me: " << evt.h.n_me << '\n';
  os << "  weights: " << evt.h.w[0] << '\n';
  os << "  random numbers: " << evt.h._r(0) << '\n';
  os << "   e: " << evt.h.e(0,2) << '\n';
  os << "   px: " << evt.h.px(0,2) << '\n';
  os << "   py: " << evt.h.py(0,2) << '\n';
  os << "   pz: " << evt.h.pz(0,2) << '\n';
  os << "   x1: " << evt.h.x1[0] << '\n';
  os << "   x2: " << evt.h.x2[0] << '\n';
  os << "    y: " << evt.h.y(0,0) << '\n';
  os << "  phi: " << evt.h.phi(0,0) << '\n';
  os << "   c0: " << evt.h._c0(0,2).real() << '\n';
  os << "   c1: " << evt.h._c1(0,2).real() << '\n';
  os << "   c2: " << evt.h._c2(0,2).real() << '\n';
  os << "   c2: " << evt.h._c3(0,2).real() << '\n';
  os << " ptcl: " << evt.h.ptcl[0] << '\n';
  os << " hels: " << evt.h.hels[0] << '\n';
  os << "  hel conf idx: " << evt.h.hel_conf_idx[0] << '\n';
  os << "  active hel conf idx: " << evt.h.active_hel_conf_idx[0] << '\n';
  os << "  active hels: " << evt.h.active_hels[0] << '\n';
  os << "  sel weights: " << evt.h.hel_selection_weights[0] << '\n';
  os << "  me_real: [";
  for(int i=0;i<(int)evt.h.me_real.extent(0);++i)
   for(int j=0;j<(int)evt.h.me_real.extent(1);++j)
      os << " " << evt.h.me_real(i,j);
  os << "]\n";
  os << "  me_imag: [";
  for(int i=0;i<(int)evt.h.me_imag.extent(0);++i)
   for(int j=0;j<(int)evt.h.me_imag.extent(1);++j)
      os << " " << evt.h.me_imag(i,j);
  os << "]\n";
  os << "  me2: " << evt.h.me2[0] << '\n';
  os << "}";
  return os;
}
