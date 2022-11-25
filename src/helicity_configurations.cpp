#include "helicity_configurations.h"
#include "event_data.h"
#include "helicity_configurations_kernel.h"
#include "permutations.h"
#include "print.h"
#include "process.h"
#include "rng.h"
#include "weyl.h"
#include <array>
#include <cassert>
#include <iomanip>
#include <string>

std::string to_string(Helicity_treatment h)
{
  switch (h) {
  case Helicity_treatment::sampled:
    return "Sampling";
  case Helicity_treatment::summed:
    return "Summing";
  case Helicity_treatment::fixed:
    return "Constant";
  }
  assert(false);
  return "Unknown";
}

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

Helicity_configurations::Helicity_configurations(const Helicity_settings& s,
                                                 const Permutations& perm,
                                                 int n_ptcl)
    : _settings {s}, n_inactive_helicities {0}
{
  if (s.treatment == Helicity_treatment::fixed) {
    assert((int)s.fixed_helicities.size() == n_ptcl);
    fixed_current = 0;
    for (int i {0}; i < n_ptcl; ++i) {
      const char helicity_spec {s.fixed_helicities[i]};
      assert(helicity_spec == '+' || helicity_spec == '-');
      const Helicity helicity {helicity_spec == '+' ? Helicity::plus
                                                    : Helicity::minus};
      const int h {static_cast<int>(helicity)};
      if (h == 1)
        fixed_current |= (1 << i);
    }
    _n_helicities = 1;
  }
  else {
    _n_helicities = 1 << n_ptcl;
  }
  active_helicities.resize(_n_helicities, 1);
  if (s.cached_summing()) {
    const int final_idx {perm.get_final()};
    // Disable all helicities with "-" at this position, because the
    // corresponding amplitudes are calculated along with the corresponding "+"
    // configuration at that index for cached summing, by re-using the (n -
    // 1)-current excluding the 1-current at this position (effectively doing
    // the final contraction of the BG recursion twice, without re-calculating
    // the unchanging (n - 1)-current unnecessarily).
    for (int i {0}; i < _n_helicities; ++i) {
      if (calculate_helicity(i, final_idx) == Helicity::minus)
        set_enabled(i, false);
    }
  }
  if (s.parity_symmetric_summing()) {
    const int final_idx {perm.get_final()};
    int idx {0};
    // Do not use the same index as for cached summing, such that both
    // optimisations can be combined.
    while (idx == final_idx)
      idx++;
    // Disable all helicities with "-" at this position, because the
    // corresponding amplitudes are calculated along with the corresponding "+"
    // configuration at that index for parity-symmetric summing,
    // by simply making use of the fact that QCD and QED amplitudes are
    // symmetric under the parity transformation, i.e. symmetric under flipping
    // all helicities. Hence, we can calculate one half of the amplitudes, and
    // then multiply with a factor of 2.0 at the end.
    for (int i {0}; i < _n_helicities; ++i) {
      if (calculate_helicity(i, idx) == Helicity::minus)
        set_enabled(i, false);
    }
  }
}

Helicity_configurations::~Helicity_configurations()
{
  VERBOSE("External states loop duration: ", kernel_duration.count() * 1e-6, " s");
}

void Helicity_configurations::set_enabled(int idx, bool enabled)
{
  if (active_helicities[idx] != enabled) {
    active_helicities[idx] = enabled;
    if (enabled)
      n_inactive_helicities--;
    else
      n_inactive_helicities++;
  }
}

void Helicity_configurations::set_active_helicities(Event_data& evt)
{
  evt.active_hels().clear();
  for (size_t i {0}; i < active_helicities.size(); i++) {
    if (active_helicities[i]) {
      evt.active_hels().push_back(i);
    }
  }
  evt.set_n_active_helicities(_n_helicities - n_inactive_helicities);
  evt.push_active_helicities_to_device();
}

void Helicity_configurations::reset(Event_data& evt)
{
  // Even if more than one helicity configuration index is stored (e.g. for
  // helicity sampling), we only set the first element to -1. This is a
  // convention.
  evt.hel_conf_idx()[0] = -1;
  did_sample_helicities = false;
}

bool Helicity_configurations::advance(Event_data& evt)
{
  // We use the first helicity configuration index to decide if we are in a
  // state after being reset or not, see reset(Event_data&). Also, for
  // non-sampled helicity treatments, we only have one entry anyway.
  int& main_idx {evt.hel_conf_idx()[0]};
  switch (_settings.treatment) {
  case Helicity_treatment::summed: {
    do {
      main_idx++;
    } while (main_idx < _n_helicities && !active_helicities[main_idx]);
    if (main_idx < _n_helicities) {
      evt.push_helicity_configurations_to_device();
      return true;
    }
    else {
      return false;
    }
  }
  case Helicity_treatment::sampled: {
    if (did_sample_helicities)
      return false;
    RUN_HELICITY_BLOCK_KERNEL(set_random_helicities_kernel, evt);
    did_sample_helicities = true;
    return true;
  }
  case Helicity_treatment::fixed: {
    if (main_idx != -1)
      return false;
    main_idx = fixed_current;
    evt.push_helicity_configurations_to_device();
    return true;
  }
  }
  assert(false);
  return false;
}

double Helicity_configurations::sampling_factor() const
{
  if (_settings.treatment == Helicity_treatment::sampled) {
    return n_active_helicities() / (double)_n_helicities;
  }
  return 1.0;
}

void Helicity_configurations::precalculate_all_external_states(
    Event_data& evt, const Process& proc) const
{
  for (int h {0}; h < 2; ++h) {
    construct_external_state(evt, proc, static_cast<Helicity>(h));
  }
}

void Helicity_configurations::precalculate_external_states(
    Event_data& evt, const Process& proc) const
{
  construct_external_state(evt, proc);
}

void Helicity_configurations::construct_external_state(Event_data& evt,
                                                       const Process& proc,
                                                       Helicity helicity) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  const int n_ptcl = evt.n_ptcl();
  for (int p {0}; p < n_ptcl; ++p) {
    const Ptcl_num ptcl {proc.particle_all_outgoing(p)};
    RUN_KERNEL(construct_external_state_kernel, evt, p, ptcl, helicity);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void Helicity_configurations::debug_current(const Event_data& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  for (int i {0}; i < evt.n_helicity_blocks(); ++i) {
    print(MARK_DEBUG, "Helicity configuration for block ", std::setw(3), i,
          ": ", std::setw(3), evt.hel_conf_idx()[i], " = (");
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      print(evt.helicity(i, p));
    }
    println(")");
  }
}

void Helicity_configurations::debug_enabled_helicities(
    const Event_data& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Enabled helicity configurations:");
  int n_active_helicities {0};
  for (size_t i {0}; i < active_helicities.size(); ++i) {
    print(MARK_DEBUG, " - ", std::setw(3), i, " (");
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      print(calculate_helicity(i, p));
    }
    println(") = ", active_helicities[i]);
    n_active_helicities += active_helicities[i];
  }
  DEBUG(n_active_helicities, " of ", active_helicities.size(),
        " helicities are active.");
}
