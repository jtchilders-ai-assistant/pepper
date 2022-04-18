#include "helicity_configurations.h"
#include "event_data.h"
#include "melia_permutations.h"
#include "print.h"
#include "process.h"
#include "rng.h"
#include "weyl.h"
#include <array>
#include <iomanip>
#include <string>

Helicity flip_helicity(Helicity h)
{
  assert(h == Helicity::plus || h == Helicity::minus);
  return static_cast<Helicity>(!static_cast<int>(h));
}

std::string to_string(Helicity_mode h)
{
  switch (h) {
  case Helicity_mode::sampling:
    return "Sampling";
  case Helicity_mode::summing:
    return "Summing";
  case Helicity_mode::cached_summing:
    return "Cached summing";
  case Helicity_mode::fixed:
    return "Fixed";
  }
}

Helicity_mode to_helicity_mode(const std::string& s)
{
  if (s.find("amp") != std::string::npos)
    return Helicity_mode::sampling;
  if (s.find("ach") != std::string::npos)
    return Helicity_mode::cached_summing;
  if (s.find("um") != std::string::npos)
    return Helicity_mode::summing;
  if (s.find("ix") != std::string::npos)
    return Helicity_mode::fixed;
  throw std::invalid_argument {"`" + s +
                               "' can not be translated to a helicity mode."};
}

Helicity_configurations::Helicity_configurations(
    Helicity_mode m, const std::string& fixed_helicities,
    const Melia_permutations& perm, int n_ptcl)
    : _mode {m}, n_inactive_helicities {0}
{
  if (m == Helicity_mode::fixed) {
    assert((int)fixed_helicities.size() == n_ptcl);
    fixed_current = 0;
    for (int i {0}; i < n_ptcl; ++i) {
      const char helicity_spec {fixed_helicities[i]};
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
  if (m == Helicity_mode::cached_summing) {
    const int final_idx {perm.get_final()};
    // Disable all helicities with "-" at this position, because they are
    // calculated along with the corresponding "+" configuration.
    for (int i {0}; i < _n_helicities; ++i) {
      if (helicity(i, final_idx) == Helicity::minus)
        set_enabled(i, false);
    }
  }
  reset();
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

bool Helicity_configurations::advance()
{
  _current++;
  switch (_mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    while (_current < _n_helicities && !active_helicities[_current])
      _current++;
    return (_current < _n_helicities);
  case Helicity_mode::sampling:
  case Helicity_mode::fixed:
    return (_current < 1);
  }
}

Helicity Helicity_configurations::helicity(const Event_data& evt, int evt_idx,
                                           int ptcl_idx) const
{
  // Determine selected helicity configuration
  int current_i = resolve_current(evt, evt_idx);
  assert((_mode == Helicity_mode::fixed && current_i == fixed_current) ||
         (current_i > -1 && current_i < _n_helicities));
  return helicity(current_i, ptcl_idx);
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
    Event_data& evt, const Process& proc, const Helicity fixed_helicity) const
{
  const int n_ptcl = evt.n_ptcl();
  const int batch_size = evt.batch_size();
  Helicity current_helicity {fixed_helicity};

  for (int p {0}; p < n_ptcl; ++p) {
    const int ptcl {proc.particle_all_outgoing(p)};
    evt.ptcl(p) = ptcl;

    for (int i {0}; i < batch_size; ++i) {

      // Resolve helicity if it is to be chosen randomly or fixed
      if (fixed_helicity == Helicity::unset) {
        current_helicity = helicity(evt, i, p);
      }

      if (ptcl == 0) {
        const CVec4 j {
            build_massless_polarisation_vector(evt.p(i, p), current_helicity)};
        evt.set_c(i, p, j, fixed_helicity);
      }
      else {
        const Weyl s {
          build_massless_spinor(evt.p(i, p), current_helicity, ptcl)};
        evt.c0(i, p, fixed_helicity) = s[0];
        evt.c1(i, p, fixed_helicity) = s[1];
      }
    }
  }
}

int Helicity_configurations::resolve_current(const Event_data& evt, int evt_idx) const
{
  switch (_mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return _current;
  case Helicity_mode::sampling: {
    // Randomly select an active helicity configuration
    int selector {r_to_int_range(evt.r(evt_idx, (evt.n_ptcl() - 2) * 4), 1,
                                 _n_helicities - n_inactive_helicities)};
    for (int i {0};; ++i) {
      if (active_helicities[i])
        selector--;
      if (selector == 0)
        return i;
    }
    assert(false);
  }
  case Helicity_mode::fixed:
    return fixed_current;
  }
}

Helicity Helicity_configurations::helicity(int conf_idx, int ptcl_idx) const
{
  return static_cast<Helicity>((conf_idx & (1 << ptcl_idx)) >> ptcl_idx);
}

void Helicity_configurations::debug_current(const Event_data& evt,
                                            int evt_idx) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  print(MARK_DEBUG, "Helicity configuration ", std::setw(3), _current, " = (");
  for (int p {0}; p < evt.n_ptcl(); ++p) {
    print(helicity(evt, evt_idx, p));
  }
  println(")");
}

void Helicity_configurations::debug_enabled_helicities(
    const Event_data& evt) const
{
  (void)evt;
#ifndef NDEBUG
  println("[DEBUG] Enabled helicity configurations:");
  int n_active_helicities {0};
  for (size_t i {0}; i < active_helicities.size(); ++i) {
    print("[DEBUG] ");
    print("- ", std::setw(3), i, " (");
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      print(helicity(i, p));
    }
    println(") = ", active_helicities[i]);
    n_active_helicities += active_helicities[i];
  }
  println("[DEBUG] ", n_active_helicities, " of ", active_helicities.size(),
          " helicities are active.");
#endif
}
