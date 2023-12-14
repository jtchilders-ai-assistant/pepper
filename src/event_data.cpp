// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "event_data.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include "timing.h"

#include <array>
#include <iomanip>

Event_data::Event_data(const Process& proc_group,
                       const Helicity_settings& hel_settings, int _batch_size,
                       int n_phase_space_random_numbers)
{
  initialise_host_data(proc_group, hel_settings, _batch_size,
                       n_phase_space_random_numbers);
  initialise_device_data(proc_group, hel_settings);
}

Event_data::~Event_data()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Output, Task::Filter_nonzero_events},
      filter_nonzero_events_duration);
  register_duration(
      {Task::Event_generation, Task::Output, Task::Pull_nonzero_events},
      pull_nonzero_events_duration);
}

Event_data::Event_data(const Event_data& evt)
{
  h = evt.h;
  copy_device_data(evt);
}

Event_data& Event_data::operator=(const Event_data& evt)
{
  h = evt.h;
  copy_device_data(evt);
  return *this;
}

void Event_data::initialise_host_data(const Process& proc_group,
                                      const Helicity_settings& hel_settings,
                                      int _batch_size,
                                      int n_phase_space_random_numbers)
{
  h.batch_size = _batch_size;
  h.n_phase_space_random_numbers = n_phase_space_random_numbers;
  h.n_active_helicities = proc_group.max_n_active_helicities();
  if (hel_settings.treatment == Helicity_treatment::sampled) {
    h.n_helicity_blocks = (_batch_size - 1) / HELICITY_BLOCK_SIZE + 1;
  }
  else {
    h.n_helicity_blocks = 1;
  }
  h.n_ptcl = proc_group.n_ptcl();
  h.n_perm = proc_group.max_n_perm_qcd();

  detail::configure_internal_state_count(h, proc_group.n_lepton_pairs());
  h.n_external_states = h.n_ptcl;

  detail::configure_helicity_state_counts(h, hel_settings.treatment);
  
  detail::configure_matrix_element_counts(h, hel_settings);

#if !CUDA_FOUND
  detail::configure_storage(h, hel_settings.treatment);
#else
  // for now, Chili is run on the host only, so we need momentum storage on the
  // host even if we otherwise run on the device
  if (proc_group.ps_generator().is_host_only()) {
    detail::configure_momentum_storage(h);
    detail::configure_x12_storage(h);
  }
#endif
  detail::configure_particle_and_helicity_storage(h, hel_settings.treatment);
  detail::configure_weight_and_me2_storage(h);
  detail::configure_scale_storage(h);
  detail::configure_biasing_storage(h);
  detail::configure_coupling_storage(h);
  detail::configure_xfx12_storage(h);
  detail::configure_flavour_channel_storage(h);
  detail::configure_active_lc_configuration_storage(h);
}

#if !CUDA_FOUND
void Event_data::pull_nonzero_events_from_device() {}
void Event_data::pull_random_numbers_from_device() {}
void Event_data::pull_weights_from_device() {}
void Event_data::pull_x12_from_device() {}
void Event_data::pull_scales_from_device() {}
void Event_data::pull_biases_from_device() {}
void Event_data::pull_alpha_s_from_device() {}
void Event_data::pull_momenta_from_device() {}
void Event_data::pull_internal_momenta_from_device() {}
void Event_data::pull_current_from_device(int) {}
void Event_data::pull_currents_from_device() {}
void Event_data::pull_me2_from_device() {}
void Event_data::pull_internal_particles_from_device() {}
void Event_data::pull_helicities_from_device() {}
void Event_data::pull_active_helicity_configuration_indexes_from_device() {}
void Event_data::pull_flavour_channels() {}
void Event_data::pull_active_lc_conf_from_device() {}

void Event_data::push_weights_to_device() {}
void Event_data::push_x12_to_device() {}
void Event_data::push_alpha_s_to_device() {}
void Event_data::push_momenta_to_device() {}
void Event_data::push_currents_to_device() {}
void Event_data::push_particles_to_device() {}
void Event_data::push_internal_particles_to_device() {}
void Event_data::push_helicities_to_device() {}
void Event_data::push_helicity_configurations_to_device() {}
void Event_data::push_active_helicities_to_device() {}
void Event_data::push_helicity_selection_weights_to_device() {}

void Event_data::initialise_device_data(const Process&,
                                        const Helicity_settings&) {}
void Event_data::copy_device_data(const Event_data&) {}

double Event_data::xs_sum() const
{
  double sum {0.0};
  for (int i {0}; i < h.batch_size; ++i)
    sum += h.w[i] * h.me2[i];
  return sum;
}

double Event_data::xs2_sum() const
{
  double sum {0.0};
  for (int i {0}; i < h.batch_size; ++i)
    sum += h.w[i] * h.w[i] * h.me2[i] * h.me2[i];
  return sum;
}

int Event_data::n_nonzero() const
{
  return std::count_if(h.w.begin(), h.w.end(), is_nonzero());
}

void Event_data::apply_weight_prefactor(double fac)
{
  for (auto& w_i : h.w)
    w_i *= fac;
}

void Event_data::set_fixed_alpha_s(double alpha_s)
{
  std::fill(h.alpha_s.begin(), h.alpha_s.end(), alpha_s);
}

void Event_data::reset_me(int perm)
{
  for (int evt_idx {0}; evt_idx < h.batch_size; ++evt_idx) {
    if (w(evt_idx) == 0.0)
      continue;
    me_real(evt_idx, perm) = 0.0;
    me_imag(evt_idx, perm) = 0.0;
  }
}

void Event_data::reset_alt_me(int perm)
{
  for (int evt_idx {0}; evt_idx < h.batch_size; ++evt_idx) {
    if (w(evt_idx) == 0.0)
      continue;
    alt_me_real(evt_idx, perm) = 0.0;
    alt_me_imag(evt_idx, perm) = 0.0;
  }
}

#endif

void Event_data::debug_w(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Weight for evt ", evt + 1, "/", h.batch_size, " is on device");
#else
  DEBUG("Weight for evt ", evt + 1, "/", h.batch_size, " = ", w(evt));
#endif
}

void Event_data::debug_r(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Random numbers for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  DEBUG("Random numbers for evt ", evt + 1, "/", h.batch_size, ':');
  for (int ptcl {2}; ptcl < h.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", r_rambo(evt, ptcl, 0));
    DEBUG("p #", ptcl, " = ", r_rambo(evt, ptcl, 1));
    DEBUG("p #", ptcl, " = ", r_rambo(evt, ptcl, 2));
    DEBUG("p #", ptcl, " = ", r_rambo(evt, ptcl, 3));
  }
  for (int i {0}; i < h.n_helicity_blocks; ++i) {
    DEBUG("h #", i, " = ", r_hel(i));
  }
#endif
}

void Event_data::debug_p(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Momenta for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  DEBUG("External momenta for evt ", evt + 1, "/", h.batch_size, ':');
  for (int ptcl {0}; ptcl < h.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", p(evt, ptcl), ", m = ", p(evt, ptcl).signed_abs());
  }
#endif
}

void Event_data::debug_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Currents for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  if (h.n_external_helicity_states == h.n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    DEBUG("External currents for evt ", evt + 1, "/", h.batch_size, ':');
    for (int p {0}; p < h.n_ptcl; ++p) {
      CVec4 current {c(evt, p, Helicity::unset)};
      DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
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
        CVec4 current {c(evt, p, static_cast<Helicity>(hel))};
        DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
      }
    }
  }
#endif
}

void Event_data::debug_internal_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", h.batch_size, ':');
  const int block {evt / HELICITY_BLOCK_SIZE};
  for (int c {0}; c < h.n_internal_states; ++c) {
    CVec4 current {internal_c(evt, c)};
    DEBUG("j #", c, " (", std::setw(2), internal_ptcl(block, c), ' ',
          internal_helicity(block, c), ") = ", current);
  }
}

void Event_data::debug_me(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Matrix elements for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  DEBUG("Matrix elements:");
  for (int p {0}; p < h.n_perm; ++p) {
    C me {me_real(evt, p), me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
#endif
}

std::ostream& operator<<(std::ostream& os, const Event_data& evt)
{
  os << "{\n";
  os << "  batch_size: " << evt.h.batch_size << '\n';
  os << "  n_helicity_blocks: " << evt.h.n_helicity_blocks << '\n';
  os << "  n_active_helicities: " << evt.h.n_active_helicities << '\n';
  os << "  n_ptcl: " << evt.h.n_ptcl << '\n';
  os << "  n_perm: " << evt.h.n_perm << '\n';
  os << "  n_internal_states: " << evt.h.n_internal_states << '\n';
  os << "  n_external_states: " << evt.h.n_external_states << '\n';
  os << "  n_external_helicity_states: " << evt.h.n_external_helicity_states << '\n';
  os << "  n_me: " << evt.h.n_me << '\n';
  os << "  weights: " << evt.h.w << '\n';
  os << "  random numbers: " << evt.h.r << '\n';
  os << "   e: " << evt.h.e << '\n';
  os << "   px: " << evt.h.px << '\n';
  os << "   py: " << evt.h.py << '\n';
  os << "   pz: " << evt.h.pz << '\n';
  os << "   x1: " << evt.h.x1 << '\n';
  os << "   x2: " << evt.h.x2 << '\n';
#if !CUDA_FOUND
  os << "    y: " << evt.h.y << '\n';
  os << "  phi: " << evt.h.phi << '\n';
#endif
  os << "   c0: " << evt.h.c0 << '\n';
  os << "   c1: " << evt.h.c1 << '\n';
  os << "   c2: " << evt.h.c2 << '\n';
  os << "   c2: " << evt.h.c3 << '\n';
  os << " ptcl: " << evt.h.ptcl << '\n';
  os << " hels: " << evt.h.hels << '\n';
  os << "  hel conf idx: " << evt.h.hel_conf_idx << '\n';
  os << "  active hel conf idx: " << evt.h.active_hel_conf_idx << '\n';
  os << "  active hels: " << evt.h.active_hels << '\n';
  os << "  sel weights: " << evt.h.hel_selection_weights << '\n';
  os << "  me_real: " << evt.h.me_real << '\n';
  os << "  me_imag: " << evt.h.me_imag << '\n';
  os << "  me2: " << evt.h.me2 << '\n';
  os << "}";
  return os;
}
