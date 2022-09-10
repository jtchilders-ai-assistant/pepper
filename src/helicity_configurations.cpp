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

Helicity flip_helicity(Helicity h)
{
  assert(h == Helicity::plus || h == Helicity::minus);
  return static_cast<Helicity>(!static_cast<int>(h));
}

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
      if (helicity(i, final_idx) == Helicity::minus)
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
      if (helicity(i, idx) == Helicity::minus)
        set_enabled(i, false);
    }
  }
  reset();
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

bool Helicity_configurations::advance(Event_data& evt)
{
  switch (_settings.treatment) {
  case Helicity_treatment::summed: {
    do {
      _current++;
    } while (_current < _n_helicities && !active_helicities[_current]);
    return (_current < _n_helicities);
  }
  case Helicity_treatment::sampled: {
    if (_current != -1)
      return false;
    int selector {ri(evt.r_hel(), 1, _n_helicities - n_inactive_helicities)};
    for (int i {0};; ++i) {
      if (active_helicities[i])
        selector--;
      if (selector == 0) {
        _current = i;
        return true;
      }
    }
    assert(false);
  }
  case Helicity_treatment::fixed: {
    if (_current != -1)
      return false;
    _current = fixed_current;
    return true;
  }
  }
  assert(false);
}

Helicity Helicity_configurations::helicity(int ptcl_idx) const
{
  // Determine selected helicity configuration
  assert((_settings.treatment == Helicity_treatment::fixed &&
          _current == fixed_current) ||
         (_settings.treatment != Helicity_treatment::fixed &&
          (_current > -1 && _current < _n_helicities)));
  return helicity(_current, ptcl_idx);
}

Helicity Helicity_configurations::helicity(int conf_idx, int ptcl_idx) const
{
  auto h = static_cast<Helicity>((conf_idx & (1 << ptcl_idx)) >> ptcl_idx);
  if (ptcl_idx < 2)
    h = flip_helicity(h);
  return h;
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

void Helicity_configurations::construct_external_state(
    Event_data& evt, const Process& proc, Helicity fixed_helicity) const
{
  const int n_ptcl = evt.n_ptcl();
  for (int p {0}; p < n_ptcl; ++p) {
    const Ptcl_num ptcl {proc.particle_all_outgoing(p)};
    // Resolve helicity if it is to be chosen randomly or fixed
    Helicity current_helicity {fixed_helicity};
    if (fixed_helicity == Helicity::unset) {
      current_helicity = helicity(p);
    }
    construct_external_state(evt, p, ptcl, fixed_helicity, current_helicity);
  }

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_currents_from_device();
}

#if !CUDA_FOUND
void Helicity_configurations::construct_external_state(
    Event_data& evt, int p, Ptcl_num ptcl, Helicity storage_helicity,
    Helicity physics_helicity) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {
    construct_external_state_kernel(evt, i, p, ptcl, storage_helicity,
                                    physics_helicity);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}
#endif

void Helicity_configurations::debug_current(const Event_data& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  print(MARK_DEBUG, "Helicity configuration ", std::setw(3), _current, " = (");
  for (int p {0}; p < evt.n_ptcl(); ++p) {
    print(helicity(p));
  }
  println(")");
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
      print(helicity(i, p));
    }
    println(") = ", active_helicities[i]);
    n_active_helicities += active_helicities[i];
  }
  DEBUG(n_active_helicities, " of ", active_helicities.size(),
        " helicities are active.");
}
