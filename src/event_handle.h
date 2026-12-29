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
#include "sycl_engine/sycl_context.h"
#include "Kokkos_Core.hpp"
#include <algorithm>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

// --- USM fast paths for host<->device copies (native SYCL builds only) ----
// Event_data uses Kokkos::DefaultExecutionSpace::array_layout for both host
// and device views, so matching views are layout-compatible and contiguous.
// A single USM memcpy per view is sufficient and avoids Kokkos deep_copy
// queue/dispatch overhead. Falls back to Kokkos::deep_copy otherwise.
namespace detail {
template <typename H, typename D>
inline void usm_copy(H& dst, const D& src)
{
#if PEPPER_HAS_NATIVE_SYCL
  static_assert(std::is_same<typename H::value_type, typename D::value_type>::value,
                "host/device view value_type mismatch");
  std::size_t n = 1;
  for (int i = 0; i < static_cast<int>(D::rank); ++i) n *= src.extent(i);
  pepper::sycl_engine::queue().memcpy(dst.data(), src.data(),
      n * sizeof(typename D::value_type)).wait();
#else
  Kokkos::deep_copy(dst, src);
#endif
}
template <typename H, typename D>
inline void usm_copy_range(H& dst, std::size_t dst_off, const D& src,
                           std::size_t src_off, std::size_t count)
{
#if PEPPER_HAS_NATIVE_SYCL
  static_assert(std::is_same<typename H::value_type, typename D::value_type>::value,
                "host/device view value_type mismatch");
  pepper::sycl_engine::queue().memcpy(dst.data() + dst_off, src.data() + src_off,
      count * sizeof(typename D::value_type)).wait();
#else
  auto d_sub = Kokkos::subview(dst, std::make_pair(dst_off, dst_off + count));
  auto s_sub = Kokkos::subview(src, std::make_pair(src_off, src_off + count));
  Kokkos::deep_copy(d_sub, s_sub);
#endif
}

// Host-side scalar fill for Event_data host views. These views live in
// Kokkos::HostSpace, so no device dispatch is needed (and none is allowed on
// the native path, where the host must not enqueue work for a plain fill).
template <typename V>
inline void host_fill(V& view, const typename V::value_type& value)
{
  std::size_t n {1};
  for (int i {0}; i < static_cast<int>(V::rank); ++i)
    n *= view.extent(i);
  if (n == 0)
    return;
  std::fill(view.data(), view.data() + n, value);
}

// Copy the column slab [j0, j1) of two LayoutLeft-compatible 2-D views.
// Matches Kokkos::subview(view, Kokkos::ALL, pair(j0, j1)) semantics while
// using a single contiguous USM memcpy when the slab is densely packed.
template <typename H, typename D>
inline void usm_copy_columns(H& dst, const D& src, std::size_t j0,
                             std::size_t j1)
{
#if PEPPER_HAS_NATIVE_SYCL
  static_assert(std::is_same<typename H::value_type, typename D::value_type>::value,
                "host/device view value_type mismatch");
  const std::size_t n0 {src.extent(0)};
  const std::size_t dst_stride {dst.stride(1)};
  const std::size_t src_stride {src.stride(1)};
  auto& queue {pepper::sycl_engine::queue()};
  if (dst_stride == n0 && src_stride == n0) {
    queue.memcpy(dst.data() + j0 * n0, src.data() + j0 * n0,
                 n0 * (j1 - j0) * sizeof(typename D::value_type));
  }
  else {
    for (std::size_t j {j0}; j < j1; ++j)
      queue.memcpy(dst.data() + j * dst_stride,
                   src.data() + j * src_stride,
                   n0 * sizeof(typename D::value_type));
  }
  queue.wait();
#else
  auto d_sub = Kokkos::subview(dst, Kokkos::ALL, std::make_pair(j0, j1));
  auto s_sub = Kokkos::subview(src, Kokkos::ALL, std::make_pair(j0, j1));
  Kokkos::deep_copy(d_sub, s_sub);
#endif
}
} // namespace detail

#define HELICITY_BLOCK_SIZE 32

class Process;

enum class Event_data_component {
  none = 0,
  leading_colour_configuration = 1<<0,
  random_numbers = 1<<1,
};
BITMASK_DEFINE_MAX_ELEMENT(Event_data_component, random_numbers);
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
  // Fused replacement for xs_sum()+xs2_sum()+n_nonzero(): a single kernel
  // launch and a single host<->device sync instead of three.
  void xs_sum_xs2_sum_n_nonzero(double& sum, double& sum2, int& n_nonzero) const;

  int n_nonzero() const;
  int n_nan() const;
  int n_negative() const;
  void reset_weights();
  void apply_weight_prefactor(double);
  void reset_phase_space_weights();
  void reset_weights_and_phase_space_weights();
  void multiply_weights_by_phase_space_weights();
  void apply_me2_prefactor(double);
  void multiply_weights_by_me2();
  void multiply_weights_by_phase_space_weights_and_me2();

  int flav_channel(const int& evt) const { return h.flav_channels[evt]; }
  void set_flav_channel(const int& evt, const int& i) { h.flav_channels[evt] = i; }


  void set_fixed_alpha_s(double val){
    detail::host_fill(h.alpha_s, val);
#if PEPPER_HAS_NATIVE_SYCL
    if (device.alpha_s.extent(0) != 0)
      pepper::sycl_engine::queue().fill(device.alpha_s.data(), val,
          static_cast<std::size_t>(device.alpha_s.extent(0)));
#else
    Kokkos::deep_copy(device.alpha_s,val);
#endif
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

  void pull_nonzero_events_from_device();

  template<typename T, typename buffer_type,typename host_type>
  void copy_buffer_2d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const;
  template<typename T, typename buffer_type,typename host_type>
  void copy_buffer_1d(const buffer_type& dev_buffer,const host_type& host_obj,const int& num_nonzero) const;

  void pull_flav_proc_random_numbers_from_device() const
  {
    auto range = std::make_pair(
        (h.n_phase_space_random_numbers + 1) * h.batch_size,
        (h.n_phase_space_random_numbers + 2) * h.batch_size);
    detail::usm_copy_range(h._r, static_cast<std::size_t>(range.first), device._r,
                          static_cast<std::size_t>(range.first),
                          static_cast<std::size_t>(range.second - range.first));
  };

  void pull_random_numbers_from_device() const
  {
    detail::usm_copy(h._r, device._r);
  };
  void pull_weights_from_device() const
  {
    detail::usm_copy(h.w, device.w);
  };
  void pull_phase_space_weights_from_device() const
  {
    detail::usm_copy(h.ps_w, device.ps_w);
  };
  void pull_x12_from_device() const
  {
    detail::usm_copy(h.x1, device.x1);
    detail::usm_copy(h.x2, device.x2);
  }
  void pull_scales_from_device() const
  {
    detail::usm_copy(h.mu2, device.mu2);
  }
  void pull_biases_from_device() const
  {
    detail::usm_copy(h.ps_bias, device.ps_bias);
  }
  void pull_alpha_s_from_device() const
  {
    detail::usm_copy(h.alpha_s, device.alpha_s);
  }
  void pull_momenta_from_device() const
  {
    detail::usm_copy(h.e, device.e);
    detail::usm_copy(h.px, device.px);
    detail::usm_copy(h.py, device.py);
    detail::usm_copy(h.pz, device.pz);
  }
  void pull_internal_momenta_from_device() const
  {
    detail::usm_copy(h.e, device.e);
    detail::usm_copy(h.px, device.px);
    detail::usm_copy(h.py, device.py);
    detail::usm_copy(h.pz, device.pz);
  }
  void pull_current_from_device(int c) const
  {
    const std::size_t j0 {static_cast<std::size_t>(c * h.batch_size)};
    const std::size_t j1 {static_cast<std::size_t>((c + 1) * h.batch_size)};
    detail::usm_copy_columns(h._c0, device._c0, j0, j1);
    detail::usm_copy_columns(h._c1, device._c1, j0, j1);
    detail::usm_copy_columns(h._c2, device._c2, j0, j1);
    detail::usm_copy_columns(h._c3, device._c3, j0, j1);
  }
  void pull_currents_from_device() const
  {
    detail::usm_copy(h._c0, device._c0);
    detail::usm_copy(h._c1, device._c1);
    detail::usm_copy(h._c2, device._c2);
    detail::usm_copy(h._c3, device._c3);
  }
  void pull_me2_from_device() const { detail::usm_copy(h.me2, device.me2); }
  void pull_internal_particles_from_device() const
  {
    detail::usm_copy(h.ptcl, device.ptcl);
  }
  void pull_helicities_from_device() const
  {
    detail::usm_copy(h.hels, device.hels);
  }
  void pull_active_helicity_configuration_indexes_from_device() const
  {
    detail::usm_copy(h.active_hel_conf_idx, device.active_hel_conf_idx);
  }
  void pull_flavour_channels() const
  {
    detail::usm_copy(h.flav_channels, device.flav_channels);
  }
  void pull_active_lc_conf_from_device() const
  {
    detail::usm_copy(h.active_lc_conf_idx, device.active_lc_conf_idx);
  }
  void push_random_numbers_to_device() {detail::usm_copy(device._r,h._r);};
  void push_weights_to_device() {detail::usm_copy(device.w,h.w);};
  void push_phase_space_weights_to_device() {
    detail::usm_copy(device.ps_w,h.ps_w);
  };
  void push_x12_to_device(){
    detail::usm_copy(device.x1,h.x1);
    detail::usm_copy(device.x2,h.x2);
  };
  void push_alpha_s_to_device(){
    detail::usm_copy(device.alpha_s,h.alpha_s);
  }
  void push_momenta_to_device(){
    detail::usm_copy(device.e, h.e);
    detail::usm_copy(device.px, h.px);
    detail::usm_copy(device.py, h.py);
    detail::usm_copy(device.pz, h.pz);
  };
  void push_current_to_device(int c) {
    const std::size_t j0 {static_cast<std::size_t>(c * h.batch_size)};
    const std::size_t j1 {static_cast<std::size_t>((c + 1) * h.batch_size)};
    detail::usm_copy_columns(device._c0, h._c0, j0, j1);
    detail::usm_copy_columns(device._c1, h._c1, j0, j1);
    detail::usm_copy_columns(device._c2, h._c2, j0, j1);
    detail::usm_copy_columns(device._c3, h._c3, j0, j1);
  }
  void push_currents_to_device() {
    detail::usm_copy(device._c0, h._c0);
    detail::usm_copy(device._c1, h._c1);
    detail::usm_copy(device._c2, h._c2);
    detail::usm_copy(device._c3, h._c3);
  };
  void push_particles_to_device() {
    // Skip redundant re-uploads: the pushed content is compared against the
    // last upload, so identical re-pushes (e.g. the per-batch flavour-channel
    // cycle in Process::advance) become host-only no-ops.
    const int n {static_cast<int>(h.ptcl.extent(0))};
    if (pushed_ptcl_cache_.size() == static_cast<size_t>(n) &&
        std::equal(pushed_ptcl_cache_.begin(), pushed_ptcl_cache_.end(),
                   h.ptcl.data()))
      return;
    detail::usm_copy(device.ptcl, h.ptcl);
    pushed_ptcl_cache_.assign(h.ptcl.data(), h.ptcl.data() + n);
  };
  void push_me2_to_device() {
    detail::usm_copy(device.me2,h.me2);
  };
  void push_internal_particles_to_device() {
    push_particles_to_device();
  };
  void push_helicities_to_device() {
    detail::usm_copy(device.hels,h.hels);
  };
  void push_helicity_configurations_to_device() {
    detail::usm_copy(device.hel_conf_idx,h.hel_conf_idx);
  };
  void push_active_helicities_to_device() {
    detail::usm_copy(device.active_hels, h.active_hels);
    detail::usm_copy(device.n_active_helicities, h.n_active_helicities);
  };
  void push_active_helicities_to_device(const std::vector<int>& acthel) {
    // All per-flavour-channel masks push into the same device-side views;
    // cache the last-pushed content here so a repeat push of an unchanged
    // configuration is a no-op. The device view is grown on demand but never
    // shrunk, so alternating channel configurations don't realloc.
    if (pushed_active_hels_valid_ && pushed_active_hels_ == acthel)
      return;
    const std::size_t need {acthel.size()};
    if (static_cast<std::size_t>(device.active_hels.extent(0)) < need)
      Kokkos::resize(device.active_hels, need);
    if (need > 0) {
#if PEPPER_HAS_NATIVE_SYCL
      pepper::sycl_engine::queue().memcpy(device.active_hels.data(),
          acthel.data(), need * sizeof(int)).wait();
#else
      auto sub = Kokkos::subview(device.active_hels,
                                 Kokkos::pair<std::size_t, std::size_t> {0, need});
      Kokkos::View<int const*, Kokkos::HostSpace> h_active_hels(acthel.data(), need);
      Kokkos::deep_copy(sub, h_active_hels);
#endif
    }
    h.active_hels = Kokkos::create_mirror_view(Kokkos::HostSpace(), device.active_hels);
    h.n_active_helicities() = static_cast<int>(need);
    detail::usm_copy(device.n_active_helicities, h.n_active_helicities);
    pushed_active_hels_ = acthel;
    pushed_active_hels_valid_ = true;
  };
  void push_helicity_selection_weights_to_device() {
    const int n {static_cast<int>(h.hel_selection_weights.extent(0))};
    if (pushed_hel_sel_weights_cache_.size() == static_cast<size_t>(n) &&
        std::equal(pushed_hel_sel_weights_cache_.begin(),
                   pushed_hel_sel_weights_cache_.end(),
                   h.hel_selection_weights.data()))
      return;
    detail::usm_copy(device.hel_selection_weights,h.hel_selection_weights);
    pushed_hel_sel_weights_cache_.assign(h.hel_selection_weights.data(),
                                         h.hel_selection_weights.data() + n);
  };

  int proc_idx {0};

  Event_data<Kokkos::DefaultExecutionSpace::memory_space> device;
  Event_data<Kokkos::HostSpace> h;
  
  // The data we need for the downstream processing of nonzero events. At the
  // moment, this is only needed to steer what data is copied when calling
  // pull_nonzero_events_from_device. Note that momenta, weights and squared
  // matrix elements are always considered to be required.
  Event_data_components required_nonzero_event_data_components;

private:
  mutable double filter_nonzero_events_duration {0.0};
  mutable double pull_nonzero_events_duration {0.0};
  // Caches of the last content pushed to the device by the push_*_to_device
  // paths above; used to skip redundant synchronous H2D copies when the host
  // data is unchanged (e.g. per-batch flavour-channel cycling).
  mutable std::vector<int> pushed_ptcl_cache_;
  mutable std::vector<double> pushed_hel_sel_weights_cache_;
  mutable std::vector<int> pushed_active_hels_;
  mutable bool pushed_active_hels_valid_ {false};
};

namespace detail {

template<typename view_type>
void resize_and_init_1d(view_type& view,const int& size,const double init){
  Kokkos::resize(view,size);
  host_fill(view, static_cast<typename view_type::value_type>(init));
}

template <typename T>
void configure_helicity_state_counts(
    T& data, const Pepper::Helicity_treatment hel_treatment)
{
  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  data.n_external_helicity_states = data.n_ptcl;
  if (hel_treatment == Pepper::Helicity_treatment::summed)
    data.n_external_helicity_states *= 2;
}

template <typename T>
void configure_weight_and_me2_storage(T& data)
{
  resize_and_init_1d(data.w,data.batch_size,1.0);
  resize_and_init_1d(data.ps_w,data.batch_size,1.0);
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
  host_fill(data.e, 0.0);
  Kokkos::resize(data.px,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  host_fill(data.px, 0.0);
  Kokkos::resize(data.py,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  host_fill(data.py, 0.0);
  Kokkos::resize(data.pz,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  host_fill(data.pz, 0.0);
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
  host_fill(data.me_real, 0.0);
  Kokkos::resize(data.me_imag,data.batch_size,data.n_me);
  host_fill(data.me_imag, 0.0);
}

template <typename T>
void configure_storage(T& data, const Pepper::Helicity_treatment hel_treatment)
{
  // Random numbers for sampling momenta
  int n_random_numbers {data.batch_size * data.n_phase_space_random_numbers};
  // Random numbers for unweighting
  // TODO: Make this dependent on the unweighting_disabled setting.
  n_random_numbers += data.batch_size;
  // Random numbers for flavour process channel selection
  n_random_numbers += data.batch_size;
  // Random numbers for leading colour configuration selection
  // TODO: Make this dependent on whether we actually select this
  n_random_numbers += data.batch_size;
  // Optionally add one random number for helicity sampling
  if (hel_treatment == Pepper::Helicity_treatment::sampled)
    n_random_numbers += data.n_helicity_blocks;
  resize_and_init_1d(data._r, n_random_numbers, -1.0);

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
void configure_particle_and_helicity_storage(
    T& data, const Pepper::Helicity_treatment hel_treatment)
{
  if (hel_treatment == Pepper::Helicity_treatment::sampled) {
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
void configure_internal_state_count(T& data, int n_lepton_pairs)
{
  assert(n_lepton_pairs > -1 && n_lepton_pairs < 2);
  data.n_internal_states = (data.n_ptcl * (data.n_ptcl - 1)) / 2;
  // add one additional current for the simultaneous computation
  // of Z/photon currents
  if (n_lepton_pairs == 1)
    data.n_internal_states++;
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
