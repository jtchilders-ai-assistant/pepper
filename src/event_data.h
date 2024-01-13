// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_EVENT_DATA_H
#define PEPPER_EVENT_DATA_H

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "bitmask/bitmask.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#include "config.h"
#include "cuda_utilities.h"
#include "cvec4.h"
#include "helicity_configurations.h"
#include "host_event_data.h"
#include "vec4.h"
#include <algorithm>
#include <cassert>
#include <memory>

#define HELICITY_BLOCK_SIZE 32

#if CUDA_FOUND
// We are trying to get away with a unique_ptr to a forward declaration Device_event_data,
// because it requires a CUDA compiler to compile,
// and we prefer to compile as much with the host compiler as possible.
// We an use example code for the PIMPL idiom to make this work:
// https://en.cppreference.com/w/cpp/language/pimpl
// However, for GCC < 9.2 this does not work due to a compiler bug.
// The workaround is to define a custom deleter function, see:
// https://stackoverflow.com/questions/58375922/compile-error-with-gcc-when-in-class-initializing-unique-ptr-of-incomplete-type?rq=1
class Device_event_data;
struct Device_event_data_deleter
{
  void operator()(Device_event_data*);
};
#endif

class Process;

enum class Event_data_component { leading_colour_configuration = 1 };
BITMASK_DEFINE_MAX_ELEMENT(Event_data_component, leading_colour_configuration)
using Event_data_components = bitmask::bitmask<Event_data_component>;

class Event_data {

public:
  Event_data(const Process&, const Helicity_settings&, int batch_size,
             int n_phase_space_random_numbers);
  ~Event_data();
  Event_data(const Event_data&);
  Event_data& operator=(const Event_data&);

  friend std::ostream& operator<<(std::ostream&, const Event_data&);

  int batch_size() const { return h.batch_size; }
  int n_helicity_blocks() const { return h.n_helicity_blocks; }
  int n_ptcl() const { return h.n_ptcl; }
  int n_active_helicities() const { return h.n_active_helicities; }
  int n_internal_states() const { return h.n_internal_states; }
  int auxiliary_photon_current_idx() const { return h.n_internal_states - 1; }

  double xs_sum() const;
  double xs2_sum() const;

  int n_nonzero() const;

  double& w(int evt) { return h.w[evt]; }
  double w(int evt) const { return h.w[evt]; }
  void apply_weight_prefactor(double);

  void set_fixed_alpha_s(double);

  // overweight events statistics (non-CUDA only for now)
#if !CUDA_FOUND
  int n_overweight() const { return h.n_overweight; }
  double max_overweight() const { return h.max_overweight; }
  void record_overweight(double abs_rel_w)
  {
    h.n_overweight++;
    h.max_overweight = std::max(h.max_overweight, abs_rel_w);
  }
#endif

  double r(int evt, int i) const { return h.r[i * h.batch_size + evt]; }
  void set_r(int evt, int i, double v) {h.r[i * h.batch_size + evt] = v;}
  // Convenience methods to pick the appropriate random number for each purpose.
  double r_rambo(int evt, int p, int c) const { return r(evt, (p - 2) * 4 + c); }
  double r_unweighting(int evt) const { return r(evt, h.n_phase_space_random_numbers); }
  double r_flav_proc(int evt) const { return r(evt, h.n_phase_space_random_numbers + 1); }
  double r_lc_perm(int evt) const { return r(evt, h.n_phase_space_random_numbers + 2); }
  double r_hel(int block) const { return r(block, h.n_phase_space_random_numbers + 3); }

  Vec4 p(int evt, int ptcl) const
  {
    return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
  }
  Vec4 internal_p(int evt, int i) const
  {
    return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
            internal_pz(evt, i)};
  }
  void set_p(int evt, int ptcl, const Vec4& v)
  {
    e(evt, ptcl) = v[0];
    px(evt, ptcl) = v[1];
    py(evt, ptcl) = v[2];
    pz(evt, ptcl) = v[3];
  }
  void set_internal_p(int evt, int i, const Vec4& v)
  {
    internal_e(evt, i) = v[0];
    internal_px(evt, i) = v[1];
    internal_py(evt, i) = v[2];
    internal_pz(evt, i) = v[3];
  }

  double& e(int evt, int ptcl) { return h.e[ptcl * h.batch_size + evt]; }
  double e(int evt, int ptcl) const { return h.e[ptcl * h.batch_size + evt]; }

  double& px(int evt, int ptcl) { return h.px[ptcl * h.batch_size + evt]; }
  double px(int evt, int ptcl) const { return h.px[ptcl * h.batch_size + evt]; }

  double& py(int evt, int ptcl) { return h.py[ptcl * h.batch_size + evt]; }
  double py(int evt, int ptcl) const { return h.py[ptcl * h.batch_size + evt]; }

  double& pz(int evt, int ptcl) { return h.pz[ptcl * h.batch_size + evt]; }
  double pz(int evt, int ptcl) const { return h.pz[ptcl * h.batch_size + evt]; }

  double& x1(int evt) { return h.x1[evt]; }
  double x1(int evt) const { return h.x1[evt]; }

  double& x2(int evt) { return h.x2[evt]; }
  double x2(int evt) const { return h.x2[evt]; }

  double& xfx1(int evt) { return h.xfx1[evt]; }
  double xfx1(int evt) const { return h.xfx1[evt]; }

  double& xfx2(int evt) { return h.xfx2[evt]; }
  double xfx2(int evt) const { return h.xfx2[evt]; }

  double& mu2(int evt) { return h.mu2[evt]; }
  double mu2(int evt) const { return h.mu2[evt]; }

  double& ps_bias(int evt) { return h.ps_bias[evt]; }
  double ps_bias(int evt) const { return h.ps_bias[evt]; }

  double& alpha_s(int evt) { return h.alpha_s[evt]; }
  double alpha_s(int evt) const { return h.alpha_s[evt]; }

#if !CUDA_FOUND
  double& y(int evt, int ptcl) { return h.y[(ptcl - 2) * h.batch_size + evt]; }
  double y(int evt, int ptcl) const { return h.y[(ptcl - 2) * h.batch_size + evt]; }

  double& phi(int evt, int ptcl) { return h.phi[(ptcl - 2) * h.batch_size + evt]; }
  double phi(int evt, int ptcl) const { return h.phi[(ptcl - 2) * h.batch_size + evt]; }
#endif

  double& internal_e(int evt, int i)
  {
    return h.e[(h.n_external_states + i) * h.batch_size + evt];
  }
  double internal_e(int evt, int i) const
  {
    return h.e[(h.n_external_states + i) * h.batch_size + evt];
  }
  double& internal_px(int evt, int i)
  {
    return h.px[(h.n_external_states + i) * h.batch_size + evt];
  }
  double internal_px(int evt, int i) const
  {
    return h.px[(h.n_external_states + i) * h.batch_size + evt];
  }
  double& internal_py(int evt, int i)
  {
    return h.py[(h.n_external_states + i) * h.batch_size + evt];
  }
  double internal_py(int evt, int i) const
  {
    return h.py[(h.n_external_states + i) * h.batch_size + evt];
  }
  double& internal_pz(int evt, int i)
  {
    return h.pz[(h.n_external_states + i) * h.batch_size + evt];
  }
  double internal_pz(int evt, int i) const
  {
    return h.pz[(h.n_external_states + i) * h.batch_size + evt];
  }

  CVec4 c(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return {c0(evt, i, helicity), c1(evt, i, helicity), c2(evt, i, helicity),
            c3(evt, i, helicity)};
  }
  CVec4 internal_c(int evt, int i) const
  {
    return {internal_c0(evt, i), internal_c1(evt, i), internal_c2(evt, i),
            internal_c3(evt, i)};
  }
  void set_c(int evt, int i, const CVec4& c,
             Helicity helicity = Helicity::unset)
  {
    c0(evt, i, helicity) = c[0];
    c1(evt, i, helicity) = c[1];
    c2(evt, i, helicity) = c[2];
    c3(evt, i, helicity) = c[3];
  }
  void set_internal_c(int evt, int i, const CVec4& c)
  {
    internal_c0(evt, i) = c[0];
    internal_c1(evt, i) = c[1];
    internal_c2(evt, i) = c[2];
    internal_c3(evt, i) = c[3];
  }
  C& c0(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return h.c0[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c0(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return h.c0[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C& c1(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return h.c1[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c1(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return h.c1[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C& c2(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return h.c2[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c2(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return h.c2[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C& c3(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return h.c3[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c3(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return h.c3[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }

  C& internal_c0(int evt, int c)
  {
    return h.c0[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C internal_c0(int evt, int c) const
  {
    return h.c0[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c1(int evt, int c)
  {
    return h.c1[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C internal_c1(int evt, int c) const
  {
    return h.c1[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c2(int evt, int c)
  {
    return h.c2[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C internal_c2(int evt, int c) const
  {
    return h.c2[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c3(int evt, int c)
  {
    return h.c3[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C internal_c3(int evt, int c) const
  {
    return h.c3[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }

  Ptcl_num& ptcl(int p) { return h.ptcl[p]; }
  Ptcl_num ptcl(int p) const { return h.ptcl[p]; }

  Ptcl_num& internal_ptcl(int block, int p)
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }
  Ptcl_num internal_ptcl(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }

  // The following internal_ptcl functions should only be used when not
  // sampling helicities or when accessing particles on the diagonal of the
  // Berends-Giele recursion matrix. In these cases, the helicity block does
  // not matter and we can just the first one.
  Ptcl_num& internal_ptcl(int p)
  {
    return internal_ptcl(0, p);
  }
  Ptcl_num internal_ptcl(int p) const
  {
    return internal_ptcl(0, p);
  }

  Helicity helicity(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return calculate_helicity(h.hel_conf_idx[block], p);
  }

  Helicity& internal_helicity(int block, int p)
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.hels[h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }
  Helicity internal_helicity(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.hels[h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }

  std::vector<int>& hel_conf_idx() { return h.hel_conf_idx; }
  const std::vector<int>& hel_conf_idx() const { return h.hel_conf_idx; }
  void set_hel_conf_idx(int block, int idx) { h.hel_conf_idx[block] = idx; }

  std::vector<int>& active_hel_conf_indexes() { return h.active_hel_conf_idx; }
  const std::vector<int>& active_hel_conf_indexes() const { return h.active_hel_conf_idx; }
  int active_hel_conf_idx(int block) { return h.active_hel_conf_idx[block]; }
  void set_active_hel_conf_idx(int block, int idx) { h.active_hel_conf_idx[block] = idx; }

  std::vector<int>& active_hels() { return h.active_hels; }
  const std::vector<int>& active_hels() const { return h.active_hels; }
  int active_hel(int idx) { return h.active_hels[idx]; }

  void set_n_active_helicities(int n) { h.n_active_helicities = n; }

  double& helicity_selection_weight(int idx)
  {
    return h.hel_selection_weights[idx];
  }
  double helicity_selection_weight(int idx) const
  {
    return h.hel_selection_weights[idx];
  }

  int flav_channel(int evt) const { return h.flav_channels[evt]; }
  void set_flav_channel(int evt, int i) { h.flav_channels[evt] = i; }

  int active_lc_conf(int evt) const { return h.active_lc_conf_idx[evt]; }
  void set_active_lc_conf(int evt, int i) { h.active_lc_conf_idx[evt] = i; }

  void reset_me(int perm);
  void reset_alt_me(int perm);

  double& me_real(int evt, int perm)
  {
    return h.me_real[perm * h.batch_size + evt];
  }
  double me_real(int evt, int perm) const
  {
    return h.me_real[perm * h.batch_size + evt];
  }

  double& me_imag(int evt, int perm)
  {
    return h.me_imag[perm * h.batch_size + evt];
  }
  double me_imag(int evt, int perm) const
  {
    return h.me_imag[perm * h.batch_size + evt];
  }

  double& alt_me_real(int evt, int perm)
  {
    return h.me_real[(h.n_perm + perm) * h.batch_size + evt];
  }
  double alt_me_real(int evt, int perm) const
  {
    return h.me_real[(h.n_perm + perm) * h.batch_size + evt];
  }

  double& alt_me_imag(int evt, int perm)
  {
    return h.me_imag[(h.n_perm + perm) * h.batch_size + evt];
  }
  double alt_me_imag(int evt, int perm) const
  {
    return h.me_imag[(h.n_perm + perm) * h.batch_size + evt];
  }

  double& me2(int evt) { return h.me2[evt]; }
  double me2(int evt) const { return h.me2[evt]; }
  void apply_me2_prefactor(double fac)
  {
    for (auto& me2_i : h.me2)
      me2_i *= fac;
  }

  void debug_w(int evt);
  void debug_r(int evt);
  void debug_p(int evt);
  void debug_c(int evt);
  void debug_internal_c(int evt);
  void debug_me(int evt);

  void add_required_nonzero_event_data_components(Event_data_component c)
  {
    required_nonzero_event_data_components |= c;
  }
  void pull_nonzero_events_from_device();
  void pull_random_numbers_from_device();
  void pull_weights_from_device();
  void pull_x12_from_device();
  void pull_scales_from_device();
  void pull_biases_from_device();
  void pull_alpha_s_from_device();
  void pull_momenta_from_device();
  void pull_internal_momenta_from_device();
  void pull_current_from_device(int c);
  void pull_currents_from_device();
  void pull_me2_from_device();
  void pull_internal_particles_from_device();
  void pull_helicities_from_device();
  void pull_active_helicity_configuration_indexes_from_device();
  void pull_flavour_channels();
  void pull_active_lc_conf_from_device();

  void push_weights_to_device();
  void push_x12_to_device();
  void push_alpha_s_to_device();
  void push_momenta_to_device();
  void push_currents_to_device();
  void push_particles_to_device();
  void push_internal_particles_to_device();
  void push_helicities_to_device();
  void push_helicity_configurations_to_device();
  void push_active_helicities_to_device();
  void push_helicity_selection_weights_to_device();

  int proc_idx {0};

  Host_event_data h;
#if CUDA_FOUND
  std::unique_ptr<Device_event_data, Device_event_data_deleter> d;
#endif

  // The data we need for the downstream processing of nonzero events. At the
  // moment, this is only needed to steer what data is copied when calling
  // pull_nonzero_events_from_device. Note that momenta, weights and squared
  // matrix elements are always considered to be required.
  Event_data_components required_nonzero_event_data_components;

private:
  mutable double filter_nonzero_events_duration {0.0};
  mutable double pull_nonzero_events_duration {0.0};
  void initialise_host_data(const Process&, const Helicity_settings&,
                            int _batch_size, int n_phase_space_random_numbers);
  void initialise_device_data(const Process&, const Helicity_settings&);
  void copy_device_data(const Event_data&);
};

namespace detail {

template <typename T>
void configure_helicity_state_counts(T& data,
                                     const Helicity_treatment hel_treatment)
{
  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  data.n_external_helicity_states = data.n_ptcl;
  if (hel_treatment == Helicity_treatment::summed)
    data.n_external_helicity_states *= 2;
}

template <typename T>
void configure_weight_and_me2_storage(T& data)
{
  data.w.resize(data.batch_size, 1.0);
  data.me2.resize(data.batch_size, -1.0);
  data.alpha_s.resize(data.batch_size, -1.0);
}

template <typename T>
void configure_flavour_channel_storage(T& data)
{
  data.flav_channels.resize(data.batch_size, 0.);
}

template <typename T>
void configure_active_lc_configuration_storage(T& data)
{
  data.active_lc_conf_idx.resize(data.batch_size, -1);
}

template <typename T>
void configure_scale_storage(T& data)
{
  data.mu2.resize(data.batch_size, 1.0);
}

template <typename T>
void configure_biasing_storage(T& data)
{
  data.ps_bias.resize(data.batch_size, 1.0);
}

template <typename T>
void configure_coupling_storage(T& data)
{
  data.alpha_s.resize(data.batch_size, 1.0);
}

template <typename T>
void configure_momentum_storage(T& data)
{
  data.e.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states), 0.0);
  data.px.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states), 0.0);
  data.py.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states), 0.0);
  data.pz.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states), 0.0);
}

template <typename T>
void configure_x12_storage(T& data)
{
  // Longitudinal momentum fractions
  data.x1.resize(data.batch_size, 1.0);
  data.x2.resize(data.batch_size, 1.0);
}

template <typename T>
void configure_xfx12_storage(T& data)
{
  // Products x_i * f(x_i, Q^2)
  data.xfx1.resize(data.batch_size, 1.0);
  data.xfx2.resize(data.batch_size, 1.0);
}

template <typename T> void configure_current_storage(T& data)
{
  data.c0.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c1.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c2.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c3.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
}

template <typename T> void configure_me_storage(T& data)
{
  data.me_real.resize(data.batch_size * data.n_me, 0.0);
  data.me_imag.resize(data.batch_size * data.n_me, 0.0);
}

template <typename T>
void configure_storage(T& data, const Helicity_treatment hel_treatment)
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
  if (hel_treatment == Helicity_treatment::sampled)
    n_random_numbers += data.n_helicity_blocks;
  data.r.resize(n_random_numbers, -1.0);

  configure_momentum_storage(data);
  configure_x12_storage(data);
  configure_biasing_storage(data);

  // Kinematic information (redundant, but we need some scratch storage for
  // calculations)
  data.y.resize(data.batch_size * (data.n_ptcl - 2));
  data.phi.resize(data.batch_size * (data.n_ptcl - 2));

  configure_current_storage(data);
  configure_me_storage(data);
}

template <typename T>
void configure_particle_and_helicity_storage(
    T& data, const Helicity_treatment hel_treatment)
{
  if (hel_treatment == Helicity_treatment::sampled) {
    // note that in the current context, n_active_helicities is set to the
    // maximum number of active helicities, see
    // Event_data::initialise_host_data(), hence we reserve enough storage to
    // hold the required data for any of the flavour process groups
    data.hels.resize(data.n_internal_states * data.n_active_helicities);
    data.hel_conf_idx.resize(data.n_helicity_blocks, -1);
    data.active_hel_conf_idx.resize(data.n_helicity_blocks, 0);
    data.ptcl.resize(data.n_external_states +
                     data.n_internal_states * data.n_active_helicities);
    data.hel_selection_weights.resize(data.n_active_helicities,
                                      1.0 / data.n_active_helicities);
  }
  else {
    data.hels.resize(data.n_internal_states);
    data.hel_conf_idx.resize(1, -1);
    data.active_hel_conf_idx.resize(1, 0);
    data.ptcl.resize(data.n_external_states + data.n_internal_states);

    // TODO: delete this after making sure that the helicity selection weights
    // are never accessed during summed event generation
    data.hel_selection_weights.resize(data.n_active_helicities,
                                      1.0 / data.n_active_helicities);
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
