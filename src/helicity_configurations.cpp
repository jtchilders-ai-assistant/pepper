#include "helicity_configurations.h"
#include "event_data.h"
#include "print.h"
#include "process.h"
#include "rng.h"
#include <array>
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

bool Helicity_configurations::advance()
{
  current++;
  switch (_mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return (current < n_helicities);
  case Helicity_mode::sampling:
  case Helicity_mode::fixed:
    return (current < 1);
  }
}

void Helicity_configurations::debug_current(const Event_data& evt, int evt_idx) const
{
  (void)evt;
  (void)evt_idx;
#ifndef NDEBUG
  print("Helicity configuration ", current, " = (");
  for (int p {0}; p < evt.n_ptcl(); ++p) {
    print(helicity(evt, evt_idx, p));
  }
  println(")");
#endif
}

Helicity Helicity_configurations::helicity(const Event_data& evt, int evt_idx,
                                           int particle_index) const
{
  // Determine selected helicity configuration
  int current_i = resolve_current(evt, evt_idx);
  assert((_mode == Helicity_mode::fixed && current_i == fixed_current) ||
         (current_i > -1 && current_i < n_helicities));
  return static_cast<Helicity>((current_i & (1 << particle_index)) >>
                               particle_index);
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
        const CVec4 j {
          build_massless_spinor(evt.p(i, p), current_helicity, ptcl)};
        evt.set_c(i, p, j, fixed_helicity);
      }
    }
  }
}

int Helicity_configurations::resolve_current(const Event_data& evt, int evt_idx) const
{
  switch (_mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return current;
  case Helicity_mode::sampling:
    return r_to_int_range(evt.r(evt_idx, (evt.n_ptcl() - 2) * 4), 0,
                          n_helicities - 1);
  case Helicity_mode::fixed:
    return fixed_current;
  }
}
