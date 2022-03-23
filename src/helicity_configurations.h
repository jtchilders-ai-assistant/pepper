#ifndef HELICITY_CONFIGURATIONS_H
#define HELICITY_CONFIGURATIONS_H

#include "current.h"
#include <complex>
#include <vector>

enum class Helicity { random = -1, plus, minus };

enum class Helicity_mode { sampling, summing, cached_summing };
std::string to_string(Helicity_mode);
Helicity_mode to_helicity_mode(const std::string&);

class Event_data;
class Process;
class Four_vector;

class Helicity_configurations {

public:
  Helicity_configurations(Helicity_mode m, int n_ptcl)
      : mode {m}, n_helicities {1 << n_ptcl}, active_helicities(n_helicities, 1)
  {
    reset();
  }

  void reset() { current = -1; }
  bool advance();

  void precalculate_all_external_states(Event_data&, const Process&) const;
  void precalculate_external_states(Event_data&, const Process&) const;

private:
  void
  construct_external_state(Event_data&, const Process&,
                           Helicity fixed_helicity = Helicity::random) const;
  Helicity_mode mode;
  int n_helicities;
  int current;
  std::vector<int> active_helicities;
};

Current build_polarisation_vector(const Four_vector& mom, Helicity);

#endif
