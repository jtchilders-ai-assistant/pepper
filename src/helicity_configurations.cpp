// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "helicity_configurations.h"
#include "event_handle.h"
#include "helicity_configurations_kernel.h"
#include "helicity_configurations_mask.h"
#include "permutations.h"
#include "print.h"
#include "flavour_process.h"
#include "timing.h"
#include "weyl.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iomanip>
#include <string>

using Pepper::Helicity_treatment;

Helicity_summing_options to_helicity_summing_options(const std::string& s)
{
  Helicity_summing_options opts;
  for (char c : s) {
    switch (c) {
    case 'c':
      opts |= Helicity_summing_option::cached;
      break;
    case 'p':
      opts |= Helicity_summing_option::parity_symmetric;
      break;
    default:
      throw std::invalid_argument {
          "`" + s + "' can not be translated to a helicity mode."};
    }
  }
  return opts;
}

Fixed_helicities Fixed_helicities::from_string(const char* helicities,
                                               int n_ptcl)
{
  Fixed_helicities f;
  for (int leg {0}; leg < n_ptcl; ++leg) {
    const char h {helicities[leg]};
    if (h == '+' || h == '-')
      f.legs |= std::size_t {1} << leg;
    if (h == '+')
      f.conf_bits |= std::size_t {1} << leg;
  }
  return f;
}

Helicity_configurations::Helicity_configurations(const Helicity_settings& s,
                                                 int n_ptcl)
    : _settings {s}
{
  if (s.treatment == Helicity_treatment::fixed) {
    assert((int)s.fixed_helicities.size() == n_ptcl);
    // The helicities are physical ones, also for the incoming legs.
    const Fixed_helicities fixed {
        Fixed_helicities::from_string(s.fixed_helicities.data(), n_ptcl)};
    assert(fixed.legs == (std::size_t {1} << n_ptcl) - 1);
    fixed_current = static_cast<int>(fixed.conf_bits);
    _n_helicities = 1;
  }
  else {
    _n_helicities = 1 << n_ptcl;
  }
}

Helicity_configurations::~Helicity_configurations()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::External_states_construction},
      kernel_duration);
}

void Helicity_configurations::reset(Event_handle& evt)
{
  evt.h.hel_conf_idx(0) = -1;
  needs_reset = false;
}

bool Helicity_configurations::advance(Event_handle& evt,
                                      const Helicity_configurations_mask& mask)
{
  if (needs_reset)
    return false;
  // We use the first helicity configuration index to decide if we are in a
  // state after being reset or not, see reset(Event_handle&).
  int& main_idx {evt.h.hel_conf_idx(0)};
  switch (_settings.treatment) {
  case Helicity_treatment::summed: {
    do {
      main_idx++;
    } while (main_idx < _n_helicities && !mask.enabled(main_idx));
    if (main_idx < _n_helicities) {
      evt.push_helicity_configurations_to_device();
      return true;
    }
    else {
      needs_reset = true;
      return false;
    }
  }
  case Helicity_treatment::sampled: {
    RUN_HELICITY_BLOCK_KERNEL(set_random_helicities_kernel, evt);
    needs_reset = true;
    return true;
  }
  case Helicity_treatment::fixed: {
    main_idx = fixed_current;
    evt.push_helicity_configurations_to_device();
    needs_reset = true;
    return true;
  }
  }
  assert(false);
  return false;
}

double Helicity_configurations::sampling_factor(int n_active) const
{
  if (_settings.treatment == Helicity_treatment::sampled) {
    return n_active / (double)_n_helicities;
  }
  return 1.0;
}

void Helicity_configurations::precalculate_all_external_states(
    Event_handle& evt) const
{
  for (int h {0}; h < 2; ++h) {
    construct_external_state(evt, static_cast<Helicity>(h));
  }
}

void Helicity_configurations::precalculate_external_states(
    Event_handle& evt) const
{
  construct_external_state(evt);
}

void Helicity_configurations::construct_external_state(Event_handle& evt,
                                                       Helicity helicity) const
{
  Timer timer;
  const int n_ptcl = evt.h.n_ptcl;
  const auto& smprop = sm_properties::getInstance();
  for (int p {0}; p < n_ptcl; ++p) {
    const auto fixed {std::find_if(
        fixed_currents.begin(), fixed_currents.end(),
        [p](const Fixed_external_current& f) { return f.ptcl_idx == p; })};
    if (fixed != fixed_currents.end()) {
      const std::vector<CVec4>& currents {fixed->currents};
      assert(currents.size() == 1 ||
             currents.size() == static_cast<size_t>(evt.h.batch_size));
      const bool per_event {currents.size() > 1};
      for (int i {0}; i < evt.h.batch_size; i++)
        evt.h.set_c(i, p, currents[per_event ? i : 0], helicity);
      evt.push_current_to_device(p, helicity);
    }
    else {
      const Ptcl_num ptcl {evt.h.ptcl(p)};
      RUN_KERNEL(construct_external_state_kernel, evt, p, ptcl, helicity, smprop);
    }
  }
  kernel_duration += timer.elapsed();
}

void Helicity_configurations::debug_current(const Event_handle& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  for (int i {0}; i < evt.h.n_helicity_blocks; ++i) {
    print(MARK_DEBUG, "Helicity configuration for block ", std::setw(3), i,
          ": ", std::setw(3), evt.h.hel_conf_idx(i), " = (");
    for (int p {0}; p < evt.h.n_ptcl; ++p) {
      print(evt.h.helicity(i, p));
    }
    println(")");
  }
}

void Helicity_configurations::set_fixed_current(int index, const CVec4& c)
{
  fixed_currents = {{index, {c}}};
}

void Helicity_configurations::set_fixed_currents(
    std::vector<Fixed_external_current> currents)
{
  fixed_currents = std::move(currents);
}

Helicity_configurations_mask
Helicity_configurations::restricted_mask(
    const Helicity_configurations_mask& mask) const
{
  Helicity_configurations_mask result {mask};
  if (fixed_helicities.legs != 0) {
    for (size_t i {0}; i < result.n(); i++) {
      if ((i & fixed_helicities.legs) != fixed_helicities.conf_bits)
        result.set_enabled(static_cast<int>(i), false);
    }
  }
  if (fixed_currents.empty())
    return result;
  size_t fixed_bits {0};
  for (const auto& f : fixed_currents)
    fixed_bits |= size_t {1} << f.ptcl_idx;
  const Helicity_configurations_mask unrestricted {result};
  for (size_t i {0}; i < result.n(); i++) {
    if ((i & fixed_bits) != 0) {
      result.set_enabled(static_cast<int>(i), false);
      continue;
    }
    // iterate over all subsets of the fixed bits (including the empty one)
    bool enabled {false};
    for (size_t subset {fixed_bits};; subset = (subset - 1) & fixed_bits) {
      if (unrestricted.enabled(static_cast<int>(i | subset))) {
        enabled = true;
        break;
      }
      if (subset == 0)
        break;
    }
    result.set_enabled(static_cast<int>(i), enabled);
  }
  return result;
}
