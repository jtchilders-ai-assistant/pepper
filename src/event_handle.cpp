// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_handle.h"

#include "array_layout.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include "sm.h"
#include "timing.h"

#include "pepper/config.h"

#include <iomanip>

using Pepper::Helicity_treatment;

Event_handle::Event_handle(const Process& proc_group,
                           const Helicity_settings& hel_settings,
                           long _batch_size,
                           int n_phase_space_random_numbers,
                           int n_scale_random_numbers)
{
  h.batch_size = _batch_size;
  h.n_phase_space_random_numbers = n_phase_space_random_numbers;
  h.n_scale_random_numbers = n_scale_random_numbers;
  h.n_active_helicities() = proc_group.max_n_active_helicities();
  h.helicity_treatment = hel_settings.treatment;
  // A helicity block must not span more than one warp, see internal_ptcl().
  h.n_helicity_blocks = (_batch_size - 1) / HELICITY_BLOCK_SIZE + 1;
  h.n_ptcl = proc_group.n_ptcl();
  h.n_perm = proc_group.max_n_perm_qcd();

  // The combined (coherently summed) gamma/Z current uses auxiliary photon
  // storage; reserve it exactly when both neutral bosons are active, matching
  // the mode selected in BG_recursion::configure_neutral_gauge_boson. Only the
  // neutral-boson-capable currents get an auxiliary slot (n_aux of them).
  const auto& smprops = sm_properties::getInstance();
  const bool needs_aux_photon_currents {smprops.hactive_particle(Z) &&
                                        smprops.hactive_particle(PHOTON)};
  detail::configure_internal_state_count(
      h, proc_group.n_lepton_antilepton_pairs(), needs_aux_photon_currents,
      proc_group.n_aux());
  h.n_external_states = h.n_ptcl;

  detail::configure_helicity_state_counts(h);

  detail::configure_matrix_element_counts(h, hel_settings);

  // takes care of RNG, X12, Momenta, Currents, ME-real/imag
  detail::configure_storage(h);

  detail::configure_particle_and_helicity_storage(h);
  detail::configure_weight_and_me2_storage(h);
  detail::configure_scale_storage(h);
  detail::configure_coupling_storage(h);
  detail::configure_xfx12_storage(h);
  detail::configure_flavour_channel_storage(h);
  detail::configure_active_lc_configuration_storage(h);

  // Reserve the per-permutation auxiliary-photon slot row (one entry per
  // internal current index); it is filled in BG_recursion::prepare.
  Kokkos::resize(h.aux_slot_map, h.n_ptcl * (h.n_ptcl - 1) / 2);
  Kokkos::deep_copy(h.aux_slot_map, -1);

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

void Event_handle::pull_events_from_device()
{
  Kokkos::Profiling::pushRegion(__func__);

  pull_weights_from_device();
  pull_phase_space_weights_from_device();
  pull_me2_from_device();
  pull_momenta_from_device();
  pull_scales_from_device();
  pull_alpha_s_from_device();
  pull_flavour_channels();
  pull_biases_from_device();

  if (required_nonzero_event_data_components &
      Event_data_component::leading_colour_configuration) {
    pull_active_lc_conf_from_device();
  }

  if (required_nonzero_event_data_components &
      Event_data_component::random_numbers) {
    pull_random_numbers_from_device();
  }

  if (required_nonzero_event_data_components &
      Event_data_component::jacobian_psi) {
    pull_jacobian_psi_from_device();
  }

  if (required_nonzero_event_data_components &
      Event_data_component::pdf_information) {
    // the PDF values are already on the host, see below
    pull_x12_from_device();
  }

  Kokkos::Profiling::popRegion();
}

void Event_handle::pull_nonzero_events_from_device(int n_nonzero)
{
  assert (n_nonzero >= 0);

  Kokkos::Profiling::pushRegion(__func__);
  Timer timer;

  size_t num_nonzero {static_cast<size_t>(n_nonzero)};

  // Layout of the event data (see array_layout.h)
  using Event_layout = Pepper_array_layout;

  // Type aliases for views
  using View1D_Double = Kokkos::View<double*, Event_layout>;
  using View1D_Int    = Kokkos::View<int*, Event_layout>;
  using View2D_Double = Kokkos::View<double**, Event_layout>;

  // Create device-side buffers sized to the number of non-zero events.
  View1D_Double d_buffer_me2(Kokkos::ViewAllocateWithoutInitializing("buffer_me2"), num_nonzero);
  View1D_Double d_buffer_mu2(Kokkos::ViewAllocateWithoutInitializing("buffer_mu2"), num_nonzero);
  View1D_Double d_buffer_w(Kokkos::ViewAllocateWithoutInitializing("buffer_w"), num_nonzero);
  View1D_Double d_buffer_ps_w(Kokkos::ViewAllocateWithoutInitializing("buffer_psw"), num_nonzero);
  View1D_Double d_buffer_alpha_s(Kokkos::ViewAllocateWithoutInitializing("buffer_alpha_s"), num_nonzero);
  View1D_Double d_buffer_ps_bias(Kokkos::ViewAllocateWithoutInitializing("buffer_ps_bias"), num_nonzero);
  View1D_Int d_buffer_flav_channels(Kokkos::ViewAllocateWithoutInitializing("buffer_flav_channels"), num_nonzero);
  View2D_Double d_buffer_e(Kokkos::ViewAllocateWithoutInitializing("buffer_e"), num_nonzero, h.e.extent(1));
  View2D_Double d_buffer_px(Kokkos::ViewAllocateWithoutInitializing("buffer_px"), num_nonzero, h.px.extent(1));
  View2D_Double d_buffer_py(Kokkos::ViewAllocateWithoutInitializing("buffer_py"), num_nonzero, h.py.extent(1));
  View2D_Double d_buffer_pz(Kokkos::ViewAllocateWithoutInitializing("buffer_pz"), num_nonzero, h.pz.extent(1));  

  // Create device-side buffers for optional event data components.
  View1D_Int d_buffer_active_lc_conf_idx;
  View2D_Double d_buffer_r;
  View1D_Double d_buffer_r_hel;
  View1D_Double d_buffer_jacobian_psi;
  if (required_nonzero_event_data_components &
      Event_data_component::leading_colour_configuration) {
    d_buffer_active_lc_conf_idx = View1D_Int {
        Kokkos::ViewAllocateWithoutInitializing("buffer_active_lc_conf_idx"),
        num_nonzero};
  }
  if (required_nonzero_event_data_components &
      Event_data_component::random_numbers) {
    d_buffer_r =
        View2D_Double {Kokkos::ViewAllocateWithoutInitializing("buffer_r"),
                       num_nonzero, h.r.extent(1)};
    if (h.helicity_treatment == Helicity_treatment::sampled) {
      d_buffer_r_hel = View1D_Double {
          Kokkos::ViewAllocateWithoutInitializing("buffer_r_hel"), num_nonzero};
    }
  }
  if (required_nonzero_event_data_components &
      Event_data_component::jacobian_psi) {
    d_buffer_jacobian_psi = View1D_Double {
        Kokkos::ViewAllocateWithoutInitializing("buffer_jacpsi"),
        num_nonzero};
  }
  View1D_Double d_buffer_x1, d_buffer_x2, d_buffer_xfx1, d_buffer_xfx2;
  if (required_nonzero_event_data_components &
      Event_data_component::pdf_information) {
    d_buffer_x1 = View1D_Double {
        Kokkos::ViewAllocateWithoutInitializing("buffer_x1"), num_nonzero};
    d_buffer_x2 = View1D_Double {
        Kokkos::ViewAllocateWithoutInitializing("buffer_x2"), num_nonzero};
    d_buffer_xfx1 = View1D_Double {
        Kokkos::ViewAllocateWithoutInitializing("buffer_xfx1"), num_nonzero};
    d_buffer_xfx2 = View1D_Double {
        Kokkos::ViewAllocateWithoutInitializing("buffer_xfx2"), num_nonzero};
#if !KOKKOS_LHAPDF_FOUND
    // Without LHAPDF-Kokkos, the PDFs are evaluated on the host. Push their
    // values, such that they can be filtered along with everything else.
    Kokkos::deep_copy(device.xfx1, h.xfx1);
    Kokkos::deep_copy(device.xfx2, h.xfx2);
#endif
  }

  size_t num_elements {0};

  // Loop over all events, only copy non-zero ones into device buffers
  const auto& devdata = device;
  const auto& _required_nonzero_event_data_components =
      required_nonzero_event_data_components;
  Kokkos::parallel_scan(
      "copy_nonzero_events_on_device", devdata.w.extent(0),
      KOKKOS_LAMBDA(const int& i, size_t& sum, const bool final) {
        if (devdata.w(i) != 0.0) {
          // a prefix sum keeps the events in order, unlike an atomic counter
          unsigned int idx = sum;
          if(final && idx<d_buffer_w.extent(0)) { // just a sanity check
            d_buffer_w(idx) = devdata.w(i);
            d_buffer_ps_w(idx) = devdata.ps_w(i);
            d_buffer_me2(idx) = devdata.me2(i);
            d_buffer_mu2(idx) = devdata.mu2(i);
            d_buffer_alpha_s(idx) = devdata.alpha_s(i);
            d_buffer_ps_bias(idx) = devdata.ps_bias(i);
            d_buffer_flav_channels(idx) = devdata.flav_channels(i);
            for (unsigned int j = 0; j < d_buffer_e.extent(1); ++j) {
              d_buffer_e(idx, j) = devdata.e(i, j);
              d_buffer_px(idx, j) = devdata.px(i, j);
              d_buffer_py(idx, j) = devdata.py(i, j);
              d_buffer_pz(idx, j) = devdata.pz(i, j);
            }
            if (_required_nonzero_event_data_components &
                Event_data_component::leading_colour_configuration) {
              d_buffer_active_lc_conf_idx(idx) = devdata.active_lc_conf_idx(i);
            }
            if (_required_nonzero_event_data_components &
                Event_data_component::random_numbers) {
              for (unsigned int j = 0; j < d_buffer_r.extent(1); ++j) {
                d_buffer_r(idx, j) = devdata.r(i, j);
              }
              if (devdata.helicity_treatment ==
                  Pepper::Helicity_treatment::sampled) {
                const int block {i / HELICITY_BLOCK_SIZE};
                d_buffer_r_hel(idx) = devdata.r_hel(block);
              }
            }
            if (_required_nonzero_event_data_components &
                Event_data_component::jacobian_psi) {
              d_buffer_jacobian_psi(idx) = devdata.jacobian_psi(i);
            }
            if (_required_nonzero_event_data_components &
                Event_data_component::pdf_information) {
              d_buffer_x1(idx) = devdata.x1(i);
              d_buffer_x2(idx) = devdata.x2(i);
              d_buffer_xfx1(idx) = devdata.xfx1(i);
              d_buffer_xfx2(idx) = devdata.xfx2(i);
            }
          }
          sum++;
        }
      },
      num_elements);

  assert(num_elements == num_nonzero);

  filter_nonzero_events_duration += timer.elapsed();
  timer.reset();

  // Copy the device-side buffers into the host data.
  copy_buffer_1d<double>(d_buffer_me2,h.me2,num_nonzero);
  copy_buffer_1d<double>(d_buffer_mu2,h.mu2,num_nonzero);
  copy_buffer_1d<double>(d_buffer_w,h.w,num_nonzero);
  copy_buffer_1d<double>(d_buffer_ps_w,h.ps_w,num_nonzero);
  copy_buffer_1d<double>(d_buffer_alpha_s,h.alpha_s,num_nonzero);
  copy_buffer_1d<double>(d_buffer_ps_bias,h.ps_bias,num_nonzero);
  copy_buffer_1d<int>(d_buffer_flav_channels,h.flav_channels,num_nonzero);
  copy_buffer_2d<double>(d_buffer_e, h.e, num_nonzero);
  copy_buffer_2d<double>(d_buffer_px,h.px,num_nonzero);
  copy_buffer_2d<double>(d_buffer_py,h.py,num_nonzero);
  copy_buffer_2d<double>(d_buffer_pz,h.pz,num_nonzero);

  if (required_nonzero_event_data_components &
      Event_data_component::leading_colour_configuration) {
    copy_buffer_1d<int>(d_buffer_active_lc_conf_idx, h.active_lc_conf_idx,
                        num_nonzero);
  }
  if (required_nonzero_event_data_components &
      Event_data_component::random_numbers) {
    copy_buffer_2d<double>(d_buffer_r, h.r, num_nonzero);
    if (h.helicity_treatment == Pepper::Helicity_treatment::sampled) {
      if (h.r_hel.size() < num_nonzero) {
        // While num_nonzero <= batch_size, it is very much possible that
        // num_nonzero > n_helicity_blocks. Hence, we need to increase
        // the host view, if necessary, to hold all random numbers.
        Kokkos::resize(Kokkos::WithoutInitializing, h.r_hel,
                       num_nonzero);
      }
      copy_buffer_1d<double>(d_buffer_r_hel, h.r_hel,
                             num_nonzero);
    }
  }
  if (required_nonzero_event_data_components &
      Event_data_component::jacobian_psi) {
    copy_buffer_1d<double>(d_buffer_jacobian_psi, h.jacobian_psi, num_nonzero);
  }
  if (required_nonzero_event_data_components &
      Event_data_component::pdf_information) {
    copy_buffer_1d<double>(d_buffer_x1, h.x1, num_nonzero);
    copy_buffer_1d<double>(d_buffer_x2, h.x2, num_nonzero);
    copy_buffer_1d<double>(d_buffer_xfx1, h.xfx1, num_nonzero);
    copy_buffer_1d<double>(d_buffer_xfx2, h.xfx2, num_nonzero);
  }

  pull_nonzero_events_duration += timer.elapsed();

  Kokkos::Profiling::popRegion();
}

template<typename T,typename buffer_type,typename host_type>
void Event_handle::copy_buffer_2d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const{
  // dev_buffer: this is the buffer where non-zero values have been copied
  // host_obj: this is the original host-side event data object

  // make subview of the host-side object in to which the reduced device side buffer will be copied
  const auto reduced_host = Kokkos::subview(host_obj,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
  // create a host-side memory-space compatible view to which the device-side buffer will be copied
  Kokkos::View<T**,Pepper_array_layout, Kokkos::HostSpace> tmp("host_buffer_copy",dev_buffer.extent(0),dev_buffer.extent(1));
  // copy the device buffer to the host-side memory-space compatible view
  Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp,  dev_buffer);
  // copy on the host-side which maps the memory counting properly
  Kokkos::deep_copy(reduced_host,  tmp);
}

template<typename T, typename buffer_type,typename host_type>
void Event_handle::copy_buffer_1d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const{
  // dev_buffer: this is the buffer where non-zero values have been copied
  // host_obj: this is the original host-side event data object

  // make subview of the host-side object in to which the reduced device side buffer will be copied
  const auto reduced_host = Kokkos::subview(host_obj,Kokkos::make_pair(0,num_nonzero));
  // create a host-side memory-space compatible view to which the device-side buffer will be copied
  Kokkos::View<T*,Pepper_array_layout, Kokkos::HostSpace> tmp("host_buffer_copy",dev_buffer.extent(0));
  // copy the device buffer to the host-side memory-space compatible view
  Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp,  dev_buffer);
  // copy on the host-side which maps the memory counting properly
  Kokkos::deep_copy(reduced_host,  tmp);
}

double Event_handle::xs_sum() const
{
  double sum {0.0};
  const auto& devdata = device;
  Kokkos::parallel_reduce(
      __func__, devdata.w.extent(0),
      KOKKOS_LAMBDA(const int& i, double& local_sum) {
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
      KOKKOS_LAMBDA(const int& i, double& local_sum) {
        local_sum += devdata.w(i) * devdata.w(i);
      },
      sum);
  return sum;
}

int Event_handle::n_nonzero() const
{
  int num_nonzero = 0;
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx, int& sum) {
    if(devdata.w(evt_idx) != 0) sum++;
  },num_nonzero);
  return num_nonzero;
}

int Event_handle::n_nan() const
{
  int num_nan = 0;
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx, int& sum) {
    if(std::isnan(devdata.w(evt_idx)*devdata.me2(evt_idx))) sum++;
  },num_nan);
  return num_nan;
}

int Event_handle::n_negative() const
{
  int num_negative = 0;
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx, int& sum) {
    if(devdata.w(evt_idx)*devdata.me2(evt_idx) < 0) sum++;
  },num_negative);
  return num_negative;
}

void Event_handle::reset_weights()
{
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.w.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    devdata.w(evt_idx) = 1.0;
  });
}

void Event_handle::apply_weight_prefactor(double fac)
{
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.w.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    devdata.w(evt_idx) *= fac;
  });
}

void Event_handle::reset_phase_space_weights()
{
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.ps_w.extent(0),
      KOKKOS_LAMBDA(const int& evt_idx) { devdata.ps_w(evt_idx) = 1.0; });
}

void Event_handle::multiply_weights_by_phase_space_weights()
{
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.ps_w(evt_idx);
      });
}

void Event_handle::apply_me2_prefactor(double fac)
{
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.me2.extent(0),
      KOKKOS_LAMBDA(const int& evt_idx) { devdata.me2(evt_idx) *= fac; });
}

void Event_handle::multiply_weights_by_me2()
{
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.me2(evt_idx);
      });
}

void Event_handle::multiply_weights_by_phase_space_weights_and_me2()
{
  const auto& devdata = device;
  Kokkos::parallel_for(
      __func__, device.w.extent(0), KOKKOS_LAMBDA(const int& evt_idx) {
        devdata.w(evt_idx) *= devdata.ps_w(evt_idx) * devdata.me2(evt_idx);
      });
}

void Event_handle::reset_me(int perm)
{ 
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.w.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.me_real(evt_idx, perm) = 0.0;
      devdata.me_imag(evt_idx, perm) = 0.0;
    }
  });
}

void Event_handle::reset_alt_me(int perm)
{
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.w.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.alt_me_real(evt_idx, perm, 0.0);
      devdata.alt_me_imag(evt_idx, perm, 0.0);
    }
  });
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
  if (h.helicity_treatment == Pepper::Helicity_treatment::sampled) {
    for (int i {0}; i < h.n_helicity_blocks; ++i) {
      DEBUG("h #", i, " = ", h.r_hel(i));
    }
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
  os << "  random numbers: " << evt.h.r(0, 0) << ", ...\n";
  os << "   e: " << evt.h.e(0,2) << '\n';
  os << "   px: " << evt.h.px(0,2) << '\n';
  os << "   py: " << evt.h.py(0,2) << '\n';
  os << "   pz: " << evt.h.pz(0,2) << '\n';
  os << "   x1: " << evt.h.x1[0] << '\n';
  os << "   x2: " << evt.h.x2[0] << '\n';
  os << "    y: " << evt.h.y(0,0) << '\n';
  os << "  phi: " << evt.h.phi(0,0) << '\n';
  os << "   c0: " << evt.h._c0.get(0,2).real() << '\n';
  os << "   c1: " << evt.h._c1.get(0,2).real() << '\n';
  os << "   c2: " << evt.h._c2.get(0,2).real() << '\n';
  os << "   c3: " << evt.h._c3.get(0,2).real() << '\n';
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
