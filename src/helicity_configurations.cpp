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
  throw std::invalid_argument {"`" + s +
                               "' can not be translated to a helicity mode."};
}

bool Helicity_configurations::advance()
{
  current++;
  VAR(current);
  switch (mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return (current < n_helicities);
  case Helicity_mode::sampling:
    return (current < 1);
  }
}

void Helicity_configurations::construct_external_state(
    Event_data& evt, const Process& proc, const Helicity fixed_helicity) const
{
  const int n_ptcl = evt.n_ptcl();
  const int batch_size = evt.batch_size();

  for (int p {0}; p < n_ptcl; ++p) {
    const int ptcl {proc.particle_all_outgoing(p)};

    for (int i {0}; i < batch_size; ++i) {

      // Determine selected helicity configuration
      int current_i {-1};
      if (fixed_helicity == Helicity::random) {
        current_i =
            r_to_int_range(evt.r(i, (n_ptcl - 2) * 4), 0, n_helicities - 1);
      }

      // Determine helicity
      Helicity helicity {fixed_helicity};
      if (helicity == Helicity::random) {
        helicity = static_cast<Helicity>((current_i & (1 << p)) >> p);
      }

      Vec4 mom = evt.p(i, p);

      if (ptcl == 0) {
        // TODO: Implement gluon-only case first and test it against
        // BlockGen-MELIA NOTE: It does need no rs or bs, for now, only the
        // polarisation vectors must be calculated and correctly stored for now.
        // evt.external_c0(i, p, fixed_helicity) = evt.e(i, p);

        CVec4 j {build_massless_polarisation_vector(mom, helicity)};
        (void)j;
      } else {
        // TODO: Implement quark spinor construction
      }
    }
  }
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
