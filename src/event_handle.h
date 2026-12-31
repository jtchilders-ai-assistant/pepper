/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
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
#include "event_table_placement.h"
#include "vec4.h"
#include "Kokkos_Core.hpp"
#ifdef PEPPER_SIMD_ENABLED
#include <Kokkos_SIMD.hpp>
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#define HELICITY_BLOCK_SIZE 32

#ifdef PEPPER_SIMD_ENABLED
// The host SIMD types, here so that the event storage can be sized by their
// width. The SIMD view of the event data is in simd_event_data.h.
namespace Pepper_simd {
using Simd = Kokkos::Experimental::simd<double>;
using Simd_mask = Kokkos::Experimental::simd_mask<double>;
// The number of events in a SIMD group.
inline constexpr std::size_t W {Simd::size()};
} // namespace Pepper_simd
#endif

class Process;

enum class Event_data_component {
  none = 0,
  leading_colour_configuration = 1<<0,
  random_numbers = 1<<1,
  jacobian_psi = 1<<2,
  pdf_information = 1<<3,
};
BITMASK_DEFINE_MAX_ELEMENT(Event_data_component, pdf_information);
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
      int n_phase_space_random_numbers, int n_scale_random_numbers = 0);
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
    if (c == Event_data_component::leading_colour_configuration &&
        h.helicity_treatment == Pepper::Helicity_treatment::summed &&
        device.lc_w.extent(0) == 0) {
      Kokkos::resize(device.lc_w, device.n_event_rows, device.n_perm);
    }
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

  // Copy the current of external particle p, stored for the given helicity
  void pull_current_from_device(int p, Helicity helicity) const
  {
    const int col {p + ((int(helicity) + 1) % 2) * h.n_ptcl};
    const auto columns {std::make_pair(col, col + 1)};
    h._c0.deep_copy_columns_from(device._c0, columns);
    h._c1.deep_copy_columns_from(device._c1, columns);
    h._c2.deep_copy_columns_from(device._c2, columns);
    h._c3.deep_copy_columns_from(device._c3, columns);
  }

  void pull_currents_from_device() const
  {
    h._c0.deep_copy_from(device._c0);
    h._c1.deep_copy_from(device._c1);
    h._c2.deep_copy_from(device._c2);
    h._c3.deep_copy_from(device._c3);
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

  // Copy the current of external particle p, stored for the given helicity
  void push_current_to_device(int p, Helicity helicity)
  {
    const int col {p + ((int(helicity) + 1) % 2) * h.n_ptcl};
    const auto columns {std::make_pair(col, col + 1)};
    device._c0.deep_copy_columns_from(h._c0, columns);
    device._c1.deep_copy_columns_from(h._c1, columns);
    device._c2.deep_copy_columns_from(h._c2, columns);
    device._c3.deep_copy_columns_from(h._c3, columns);
  }

  void push_currents_to_device() {
    device._c0.deep_copy_from(h._c0);
    device._c1.deep_copy_from(h._c1);
    device._c2.deep_copy_from(h._c2);
    device._c3.deep_copy_from(h._c3);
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
    // Only summed and fixed call this, and both fill entry 0 only, while every
    // block runs that same configuration.
    for (int b {1}; b < h.n_helicity_blocks; ++b)
      h.hel_conf_idx(b) = h.hel_conf_idx(0);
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

  // The process of each event on the host, if they have been loaded from an
  // Event_store. Otherwise this is empty and all events belong to `proc_idx`.
  std::vector<int> event_procs;
  int event_proc_idx(int i) const
  {
    return event_procs.empty() ? proc_idx : event_procs[i];
  }

  // The number of trials of each event, if they have been loaded from an
  // Event_store. Otherwise this is empty.
  std::vector<long> event_trials;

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

#ifdef PEPPER_SIMD_ENABLED
// Allocates the momentum and current tables as one placed block and sets
// their row count. The Kokkos::resize() calls that follow ask for the same
// sizes, so they change nothing and the tables stay in the block.
template <typename T> void place_event_tables(T& data)
{
  const int n_momenta {data.n_internal_states + data.n_external_states};
  const int n_currents {data.n_internal_states +
                        data.n_external_helicity_states};
  std::vector<int> n_columns(4, n_momenta);
  n_columns.insert(n_columns.end(), 8, n_currents);
  const L1_data_cache cache {host_l1_data_cache()};
  const Event_table_placement plan {
      plan_event_table_placement(data.batch_size, n_columns, cache)};
  // Rows are a multiple of 8, so the last SIMD group stays in bounds.
  static_assert(8 % int(Pepper_simd::W) == 0);
  data.n_event_rows = plan.n_rows;

  // Offsets count from a set-period boundary. Aligning to a huge page and
  // rounding up to whole ones lets the system back the tables with huge
  // pages, so a SIMD group needs few TLB entries.
  const std::size_t period {std::size_t(cache.line_size) * cache.n_sets /
                            sizeof(double)};
  const std::size_t huge_page {host_huge_page_size() / sizeof(double)};
  const std::size_t alignment {std::max(period, huge_page)};
  const std::size_t size {huge_page == 0 ? plan.size
                                         : (plan.size + huge_page - 1) /
                                               huge_page * huge_page};
  // Only pages first touched after the advice get huge pages.
  data.placed_tables = decltype(data.placed_tables)(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "placed_tables"),
      size + alignment);
  double* const base {data.placed_tables.data()};
  const std::size_t misalignment {
      reinterpret_cast<std::uintptr_t>(base) / sizeof(double) % alignment};
  double* const origin {base + (alignment - misalignment) % alignment};
  if (huge_page != 0)
    advise_huge_pages(origin, size * sizeof(double));
  Kokkos::deep_copy(data.placed_tables, 0.0);
  const auto table = [&](int t) { return origin + plan.offsets[t]; };

  using Momentum_table = decltype(data.e);
  data.e = Momentum_table(table(0), plan.n_rows, n_momenta);
  data.px = Momentum_table(table(1), plan.n_rows, n_momenta);
  data.py = Momentum_table(table(2), plan.n_rows, n_momenta);
  data.pz = Momentum_table(table(3), plan.n_rows, n_momenta);
  data._c0.place(table(4), table(5), plan.n_rows, n_currents);
  data._c1.place(table(6), table(7), plan.n_rows, n_currents);
  data._c2.place(table(8), table(9), plan.n_rows, n_currents);
  data._c3.place(table(10), table(11), plan.n_rows, n_currents);
}
#endif

// SIMD builds place and pad the tables, see place_event_tables().
template <typename T> void configure_event_row_count(T& data)
{
#ifdef PEPPER_SIMD_ENABLED
  place_event_tables(data);
#else
  data.n_event_rows = data.batch_size;
#endif
}

template <typename T>
void configure_weight_and_me2_storage(T& data)
{
#ifdef PEPPER_SIMD_ENABLED
  // Zero weights mask the padded events of the last SIMD group. w keeps
  // batch_size entries, since loops over the events use its extent.
  const decltype(data.w) padded_w {"w", std::size_t(data.n_event_rows)};
  data.w = Kokkos::subview(padded_w, Kokkos::make_pair(0, data.batch_size));
  Kokkos::deep_copy(data.w, 1.0);
  // The colour sum loads and stores me2 for the whole last SIMD group.
  const decltype(data.me2) padded_me2 {"me2", std::size_t(data.n_event_rows)};
  data.me2 = Kokkos::subview(padded_me2, Kokkos::make_pair(0, data.batch_size));
  Kokkos::deep_copy(data.me2, -1.0);
#else
  resize_and_init_1d(data.w,data.batch_size,1.0);
  resize_and_init_1d(data.me2,data.batch_size,-1.0);
#endif
  resize_and_init_1d(data.ps_w,data.batch_size,1.0);
  resize_and_init_1d(data.jacobian_psi,data.batch_size,1.0);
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
      data.n_event_rows, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.e,0.0);
  Kokkos::resize(data.px,
      data.n_event_rows, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.px,0.0);
  Kokkos::resize(data.py,
      data.n_event_rows, (data.n_internal_states + data.n_external_states));
  Kokkos::deep_copy(data.py,0.0);
  Kokkos::resize(data.pz,
      data.n_event_rows, (data.n_internal_states + data.n_external_states));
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
  const int n_columns {data.n_internal_states +
                        data.n_external_helicity_states};
  data._c0.resize(data.n_event_rows, n_columns);
  data._c1.resize(data.n_event_rows, n_columns);
  data._c2.resize(data.n_event_rows, n_columns);
  data._c3.resize(data.n_event_rows, n_columns);
}

template <typename T> void configure_me_storage(T& data)
{
  Kokkos::resize(data.me_real,data.n_event_rows,data.n_me);
  Kokkos::deep_copy(data.me_real,0.0);
  Kokkos::resize(data.me_imag,data.n_event_rows,data.n_me);
  Kokkos::deep_copy(data.me_imag,0.0);
}

template <typename T>
void configure_storage(T& data)
{
  configure_event_row_count(data);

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
  // Random numbers for the scale setter (appended last, such that the other
  // columns are unaffected when the scale setter needs none)
  n_random_numbers += data.n_scale_random_numbers;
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
  Kokkos::resize(data.hels,data.n_internal_states * data.n_helicity_blocks);
  resize_and_init_1d(data.hel_conf_idx,data.n_helicity_blocks,-1);
  Kokkos::resize(data.active_hel_conf_idx,data.n_helicity_blocks);
  Kokkos::resize(data.ptcl,data.n_external_states +
                   data.n_internal_states * data.n_helicity_blocks);
  resize_and_init_1d(data.hel_selection_weights,data.n_active_helicities(), 1.0 / data.n_active_helicities());
}

template <typename T>
void configure_internal_state_count(T& data,
                                    [[maybe_unused]] int n_lepton_pairs,
                                    bool needs_aux_photon_currents, int n_aux)
{
  assert(n_lepton_pairs > -1);
  const int n_real {(data.n_ptcl * (data.n_ptcl - 1)) / 2};
  data.n_internal_states = n_real;
  // For the simultaneous (coherently summed) computation of gamma/Z currents we
  // append auxiliary photon "twin" currents after the real currents: n_aux of
  // them, the largest number of neutral-boson currents alive within any single
  // permutation. This is only needed when both the Z and the photon are
  // active. See event_data::auxiliary_photon_current_idx.
  if (needs_aux_photon_currents)
    data.n_internal_states += n_aux;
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
