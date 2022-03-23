#include "helicity_configurations.h"
#include "event_data.h"
#include "print.h"
#include "process.h"
#include "rng.h"
#include <string>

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
    Event_data& evt, const Process& proc, const int fixed_helicity) const
{
  const int n_ptcl = evt.n_ptcl();
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {

    // Determine selected helicity configuration
    int current_i {-1};
    if (fixed_helicity == -1) {
      current_i =
          r_to_int_range(evt.r(i, (n_ptcl - 2) * 4), 0, n_helicities - 1);
    }

    for (int p {0}; p < n_ptcl; ++p) {

      // Determine helicity
      int helicity {fixed_helicity};
      if (helicity == -1) {
        helicity = (current_i & (1 << p)) >> p;
      }

      const int ptcl {proc.particle_all_outgoing(p)};
      (void)ptcl;
      // TODO: Construct external spinor/vector of the ptcl for given helicity
      // Then fill appropriately into evt.external_currents
      // (which holds either n_ptcl or 2*n_ptcl states, make sure indexing is
      // correct)
      //
      if (ptcl == 0) {
        // TODO: Implement gluon-only case first and test it against BlockGen-MELIA
        // NOTE: It does need no rs or bs, for now, only the polarisation vectors
        // must be calculated and correctly stored for now.
        // TODO: replace this nonsensical rhs in this assignment.
        evt.external_c0(i, p, fixed_helicity) = evt.e(i, p);
      }
    }
  }
}

void Helicity_configurations::precalculate_all_external_states(
    Event_data& evt, const Process& proc) const
{
  for (int h {0}; h < 2; ++h) {
    construct_external_state(evt, proc, h);
  }
}

void Helicity_configurations::precalculate_external_states(
    Event_data& evt, const Process& proc) const
{
  construct_external_state(evt, proc);
}
