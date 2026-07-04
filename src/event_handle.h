/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_EVENT_DATA_H
#define PEPPER_EVENT_DATA_H

#include "pepper/config.h"

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "bitmask/bitmask.h"
PEPPER_SUPPRESS_WARNINGS_POP
#include "cvec4.h"
#include "helicity_configurations.h"
#include "event_data.h"
#include "vec4.h"
#include "Kokkos_Core.hpp"
#include <algorithm>
#include <memory>

#define HELICITY_BLOCK_SIZE 32

class Process;

enum class Event_data_component {
  none = 0,
  leading_colour_configuration = 1<<0,
  random_numbers = 1<<1,
  jacobian_psi = 1<<2,
};
BITMASK_DEFINE_MAX_ELEMENT(Event_data_component, jacobian_psi);
using Event_data_components = bitmask::bitmask<Event_data_component>;

namespace detail{
  template <typename T>
  void configure_momentum_storage(T&);
  
  template <typename T>
  void configure_me_storage(T&);
}

class Event_handle {

public:
  Event_handle(const Process&, const Helicity_settings&, long batch_size,
             int n_phase_space_random_numbers);
  ~Event_handle();

  Event_handle(const Event_handle& rhs){device = rhs.device; h = rhs.h; };
  Event_handle& operator=(const Event_handle& rhs) {device= rhs.device;h=rhs.h; return (*this); };

  friend std::ostream& operator<<(std::ostream&, const Event_handle&);

  int n_ptcl() const { return h.n_ptcl; }

  double xs_sum() const;
  double xs2_sum() const;

  int n_nonzero() const;
  int n_nan() const;
  int n_negative() const;
  void reset_weights();
  void apply_weight_prefactor(double);
  void reset_phase_space_weights();
  void multiply_weights_by_phase_space_weights();
  void apply_me2_prefactor(double);
  void multiply_weights_by_me2();
  void multiply_weights_by_phase_space_weights_and_me2();

  int flav_channel(const int& evt) const { return h.flav_channels[evt]; }
  void set_flav_channel(const int& evt, const int& i) { h.flav_channels[evt] = i; }

  void reset_me(int perm);
  void reset_alt_me(int perm);

  void set_fixed_alpha_s(double val){
    Kokkos::deep_copy(h.alpha_s,val);
    Kokkos::deep_copy(device.alpha_s,val);
  }

  void debug_w(const int& evt) const;
  void debug_ps_w(const int& evt) const;
  void debug_me2(const int& evt) const;
  void debug_r(const int& evt) const;
  void debug_p(const int& evt) const;
  void debug_c(const int& evt) const;
  void debug_internal_c(const int& evt) const;
  void debug_me(const int& evt) const;
  
  void add_required_nonzero_event_data_components(Event_data_component c)
  {
    required_nonzero_event_data_components |= c;
  }

  void pull_events_from_device();
  void pull_nonzero_events_from_device(int n_nonzero);

  template<typename T, typename buffer_type,typename host_type>
  void copy_buffer_2d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const;
  template<typename T, typename buffer_type,typename host_type>
  void copy_buffer_1d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const;

  void pull_flav_proc_random_numbers_from_device() const
  {
    auto range = std::make_pair(h.n_phase_space_random_numbers + 1,
                                h.n_phase_space_random_numbers + 2);
    deep_copy(subview(h.r, Kokkos::ALL, range),
              subview(device.r, Kokkos::ALL, range));
  };

  void pull_helicity_sampling_random_numbers_from_device() const
  {
    if (h.helicity_treatment != Pepper::Helicity_treatment::sampled)
      return;
    auto range = std::make_pair(0, h.n_helicity_blocks);
    deep_copy(subview(h.r_hel, range),
              subview(device.r_hel, range));
  };

  void pull_random_numbers_from_device() const
  {
    deep_copy(h.r, device.r);
    pull_helicity_sampling_random_numbers_from_device();
  };

  void pull_weights_from_device() const
  {
    Kokkos::deep_copy(h.w, device.w);
  };

  void pull_phase_space_weights_from_device() const
  {
    Kokkos::deep_copy(h.ps_w, device.ps_w);
  };

  void pull_jacobian_psi_from_device() const
  {
    Kokkos::deep_copy(h.jacobian_psi, device.jacobian_psi);
  };

  void pull_x12_from_device() const
  {
    Kokkos::deep_copy(h.x1, device.x1);
    Kokkos::deep_copy(h.x2, device.x2);
  }

  void pull_scales_from_device() const
  {
    Kokkos::deep_copy(h.mu2, device.mu2);
  }

  void pull_biases_from_device() const
  {
    Kokkos::deep_copy(h.ps_bias, device.ps_bias);
  }

  void pull_alpha_s_from_device() const
  {
    Kokkos::deep_copy(h.alpha_s, device.alpha_s);
  }

  void pull_momenta_from_device() const
  {
    Kokkos::deep_copy(h.e, device.e);
    Kokkos::deep_copy(h.px, device.px);
    Kokkos::deep_copy(h.py, device.py);
    Kokkos::deep_copy(h.pz, device.pz);
  }

  void pull_internal_momenta_from_device() const
  {
    Kokkos::deep_copy(h.e, device.e);
    Kokkos::deep_copy(h.px, device.px);
    Kokkos::deep_copy(h.py, device.py);
    Kokkos::deep_copy(h.pz, device.pz);
  }

  void pull_current_from_device(int c) const
  {
    auto dc0 = Kokkos::subview(
        device._c0, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc0 = Kokkos::subview(
        h._c0, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(hc0, dc0);
    auto dc1 = Kokkos::subview(
        device._c1, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc1 = Kokkos::subview(
        h._c1, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(hc1, dc1);
    auto dc2 = Kokkos::subview(
        device._c2, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc2 = Kokkos::subview(
        h._c2, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(hc2, dc2);
    auto dc3 = Kokkos::subview(
        device._c3, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc3 = Kokkos::subview(
        h._c3, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(hc3, dc3);
  }

  void pull_currents_from_device() const
  {
    Kokkos::deep_copy(h._c0, device._c0);
    Kokkos::deep_copy(h._c1, device._c1);
    Kokkos::deep_copy(h._c2, device._c2);
    Kokkos::deep_copy(h._c3, device._c3);
  }

  void pull_me2_from_device() const { Kokkos::deep_copy(h.me2, device.me2); }

  void pull_internal_particles_from_device() const
  {
    Kokkos::deep_copy(h.ptcl, device.ptcl);
  }

  void pull_helicities_from_device() const
  {
    Kokkos::deep_copy(h.hels, device.hels);
  }

  void pull_active_helicity_configuration_indexes_from_device() const
  {
    Kokkos::deep_copy(h.active_hel_conf_idx, device.active_hel_conf_idx);
  }

  void pull_flavour_channels() const
  {
    Kokkos::deep_copy(h.flav_channels, device.flav_channels);
  }

  void pull_active_lc_conf_from_device() const
  {
    Kokkos::deep_copy(h.active_lc_conf_idx, device.active_lc_conf_idx);
  }

  void push_helicity_sampling_random_numbers_to_device() const
  {
    if (h.helicity_treatment != Pepper::Helicity_treatment::sampled)
      return;
    auto range = std::make_pair(0, h.n_helicity_blocks);
    deep_copy(subview(device.r_hel, range),
              subview(h.r_hel, range));
  };

  void push_random_numbers_to_device()
  {
    deep_copy(device.r, h.r);
    push_helicity_sampling_random_numbers_to_device();
  };

  void push_weights_to_device() {Kokkos::deep_copy(device.w,h.w);};

  void push_phase_space_weights_to_device() {
    Kokkos::deep_copy(device.ps_w,h.ps_w);
  };

  void push_x12_to_device(){
    Kokkos::deep_copy(device.x1,h.x1);
    Kokkos::deep_copy(device.x2,h.x2);
  };

  void push_alpha_s_to_device(){
    Kokkos::deep_copy(device.alpha_s,h.alpha_s);
  }

  void push_momenta_to_device(){
    Kokkos::deep_copy(device.e,h.e);
    Kokkos::deep_copy(device.px,h.px);
    Kokkos::deep_copy(device.py,h.py);
    Kokkos::deep_copy(device.pz,h.pz);
  };

  void push_current_to_device(int c) {
    auto dc0 = Kokkos::subview(
        device._c0, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc0 = Kokkos::subview(
        h._c0, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(dc0, hc0);
    auto dc1 = Kokkos::subview(
        device._c1, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc1 = Kokkos::subview(
        h._c1, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(dc1, hc1);
    auto dc2 = Kokkos::subview(
        device._c2, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc2 = Kokkos::subview(
        h._c2, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(dc2, hc2);
    auto dc3 = Kokkos::subview(
        device._c3, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    auto hc3 = Kokkos::subview(
        h._c3, Kokkos::ALL,
        std::make_pair(c * h.batch_size, (c + 1) * h.batch_size));
    Kokkos::deep_copy(dc3, hc3);
  }

  void push_currents_to_device() {
    Kokkos::deep_copy(device._c0,h._c0);
    Kokkos::deep_copy(device._c1,h._c1);
    Kokkos::deep_copy(device._c2,h._c2);
    Kokkos::deep_copy(device._c3,h._c3);
  };

  void push_particles_to_device() {
    Kokkos::deep_copy(device.ptcl,h.ptcl);
  };

  void push_me2_to_device() {
    Kokkos::deep_copy(device.me2,h.me2);
  };

  void push_internal_particles_to_device() {
    Kokkos::deep_copy(device.ptcl,h.ptcl);
  };

  void push_helicities_to_device() {
    Kokkos::deep_copy(device.hels,h.hels);
  };

  void push_helicity_configurations_to_device() {
    Kokkos::deep_copy(device.hel_conf_idx,h.hel_conf_idx);
  };

  void push_active_helicities_to_device() {
    Kokkos::deep_copy(device.active_hels,h.active_hels);
    Kokkos::deep_copy(device.n_active_helicities,h.n_active_helicities);
  };

  void push_helicity_selection_weights_to_device() {
    Kokkos::deep_copy(device.hel_selection_weights,h.hel_selection_weights);
  };

  int proc_idx {0};

  Event_data<Kokkos::DefaultExecutionSpace::memory_space> device;
  Event_data<Kokkos::HostSpace> h;
  
private:
  mutable double filter_nonzero_events_duration {0.0};
  mutable double pull_nonzero_events_duration {0.0};

  // The data we need for the downstream processing of nonzero events. At the
  // moment, this is only needed to steer what data is copied when calling
  // pull_nonzero_events_from_device. Note that momenta, weights and squared
  // matrix elements are always considered to be required.
  Event_data_components required_nonzero_event_data_components;
};

namespace detail {

template<typename view_type>
void resize_and_init_1d(view_type& view,const int& size,const double init){
  Kokkos::resize(view,size);
  Kokkos::deep_copy(view,init);
}

template <typename T> void configure_helicity_state_counts(T& data)
{
  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  data.n_external_helicity_states = data.n_ptcl;
  if (data.helicity_treatment == Pepper::Helicity_treatment::summed)
    data.n_external_helicity_states *= 2;
}

template <typename T>
void configure_weight_and_me2_storage(T& data)
{
  resize_and_init_1d(data.w,data.batch_size,1.0);
  resize_and_init_1d(data.ps_w,data.batch_size,1.0);
  resize_and_init_1d(data.jacobian_psi,data.batch_size,1.0);
  resize_and_init_1d(data.me2,data.batch_size,-1.0);
  resize_and_init_1d(data.alpha_s,data.batch_size,-1.0);
}

template <typename T>
void configure_flavour_channel_storage(T& data)
{
  resize_and_init_1d(data.flav_channels,data.batch_size,0.0);
}

template <typename T>
void configure_active_lc_configuration_storage(T& data)
{
  resize_and_init_1d(data.active_lc_conf_idx,data.batch_size,-1);
}

template <typename T>
void configure_scale_storage(T& data)
{
  resize_and_init_1d(data.mu2,data.batch_size,1.0);
}

template <typename T>
void configure_biasing_storage(T& data)
{
  resize_and_init_1d(data.ps_bias,data.batch_size,1.0);
}

template <typename T>
void configure_coupling_storage(T& data)
{
  resize_and_init_1d(data.alpha_s,data.batch_size,1.0);
}

template <typename T>
void configure_momentum_storage(T& data)
{
  Kokkos::resize(data.e,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.e,0.0);
  Kokkos::resize(data.px,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.px,0.0);
  Kokkos::resize(data.py,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.py,0.0);
  Kokkos::resize(data.pz,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.pz,0.0);
}

template <typename T>
void configure_x12_storage(T& data)
{
  // Longitudinal momentum fractions
  resize_and_init_1d(data.x1,data.batch_size,1.0);
  resize_and_init_1d(data.x2,data.batch_size,1.0);
}

template <typename T>
void configure_xfx12_storage(T& data)
{
  resize_and_init_1d(data.xfx1,data.batch_size,1.0);
  resize_and_init_1d(data.xfx2,data.batch_size,1.0);
}

template <typename T> void configure_current_storage(T& data)
{
  Kokkos::resize(data._c0,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c1,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c2,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c3,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
}

template <typename T> void configure_me_storage(T& data)
{
  Kokkos::resize(data.me_real,data.batch_size,data.n_me);
  Kokkos::deep_copy(data.me_real,0.0);
  Kokkos::resize(data.me_imag,data.batch_size,data.n_me);
  Kokkos::deep_copy(data.me_imag,0.0);
}

template <typename T>
void configure_storage(T& data)
{
  // Random numbers for sampling momenta
  int n_random_numbers {data.n_phase_space_random_numbers};
  // Random numbers for unweighting
  // TODO: Make this dependent on the unweighting_disabled setting.
  n_random_numbers++;
  // Random numbers for flavour process channel selection
  n_random_numbers++;
  // Random numbers for leading colour configuration selection
  // TODO: Make this dependent on whether we actually select this
  n_random_numbers++;
  Kokkos::resize(data.r, data.batch_size, n_random_numbers);
  Kokkos::deep_copy(data.r, -1.0);

  // Optionally add one random number for helicity sampling
  if (data.helicity_treatment == Pepper::Helicity_treatment::sampled)
    resize_and_init_1d(data.r_hel, data.n_helicity_blocks, -1.0);

  configure_momentum_storage(data);
  configure_x12_storage(data);
  configure_biasing_storage(data);

  // Kinematic information (redundant, but we need some scratch storage for
  // calculations)
  Kokkos::resize(data.y,data.batch_size,(data.n_ptcl - 2));
  Kokkos::resize(data.phi,data.batch_size,(data.n_ptcl - 2));

  configure_current_storage(data);
  configure_me_storage(data);
}

template <typename T>
void configure_particle_and_helicity_storage(T& data)
{
  if (data.helicity_treatment == Pepper::Helicity_treatment::sampled) {
    // note that in the current context, n_active_helicities is set to the
    // maximum number of active helicities, see
    // Event_handle::initialise_host_data(), hence we reserve enough storage to
    // hold the required data for any of the flavour process groups
    Kokkos::resize(data.hels,data.n_internal_states * data.n_active_helicities());
    resize_and_init_1d(data.hel_conf_idx,data.n_helicity_blocks,-1);
    Kokkos::resize(data.active_hel_conf_idx,data.n_helicity_blocks);
    Kokkos::resize(data.ptcl,data.n_external_states +
                     data.n_internal_states * data.n_active_helicities());
    resize_and_init_1d(data.hel_selection_weights,data.n_active_helicities(), 1.0 / data.n_active_helicities());
  }
  else {
    Kokkos::resize(data.hels,data.n_internal_states);
    resize_and_init_1d(data.hel_conf_idx,1,-1);
    Kokkos::resize(data.active_hel_conf_idx,1);
    Kokkos::resize(data.ptcl,data.n_external_states + data.n_internal_states);

    // TODO: delete this after making sure that the helicity selection weights
    // are never accessed during summed event generation
    resize_and_init_1d(data.hel_selection_weights,data.n_active_helicities(), 1.0 / data.n_active_helicities());
  }
}

template <typename T>
void configure_internal_state_count(T& data,
                                    [[maybe_unused]] int n_lepton_pairs,
                                    bool needs_aux_photon_currents)
{
  assert(n_lepton_pairs > -1);
  const int n_real {(data.n_ptcl * (data.n_ptcl - 1)) / 2};
  data.n_internal_states = n_real;
  // For the simultaneous (coherently summed) computation of gamma/Z currents we
  // append one auxiliary photon current per real current, so that the photon
  // twin of the Z current at index `current` lives at n_real + current. This
  // per-current keying supports any number of simultaneous neutral-boson
  // currents (di-boson and beyond); it is only needed when both the Z and the
  // photon are active. See event_data::auxiliary_photon_current_idx.
  if (needs_aux_photon_currents)
    data.n_internal_states += n_real;
}

template <typename T>
void configure_matrix_element_counts(T& data,
                                     const Helicity_settings& hel_settings)
{
  // For cached helicity summing, we need to store twice the number of
  // matrix elements, both for the "+" and the "-" helicity of the final
  // current.
  data.n_me = data.n_perm;
  if (hel_settings.cached_summing())
    data.n_me *= 2;
}

} // namespace detail

#endif
