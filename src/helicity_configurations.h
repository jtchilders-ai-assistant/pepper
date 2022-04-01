#ifndef HELICITY_CONFIGURATIONS_H
#define HELICITY_CONFIGURATIONS_H

#include "helicity.h"
#include <vector>

enum class Helicity_mode { sampling, summing, cached_summing };
std::string to_string(Helicity_mode);
Helicity_mode to_helicity_mode(const std::string&);

class Event_data;
class Process;

class Helicity_configurations {

public:
  Helicity_configurations(Helicity_mode m, int n_ptcl)
      : _mode {m}, n_helicities {1 << n_ptcl}, active_helicities(n_helicities, 1)
  {
    reset();
  }

  Helicity_mode mode() const { return _mode; };

  void reset() { current = -1; }
  bool advance();

  Helicity helicity(Event_data&, int evt_idx, int particle_index) const;

  void precalculate_all_external_states(Event_data&, const Process&) const;
  void precalculate_external_states(Event_data&, const Process&) const;

  void debug_current(Event_data& evt, int evt_idx) const;

private:
  void
  construct_external_state(Event_data&, const Process&,
                           Helicity fixed_helicity = Helicity::random) const;
  int resolve_current(Event_data&, int evt_idx) const;
  Helicity_mode _mode;
  int n_helicities;
  int current;
  std::vector<int> active_helicities;
};

#endif
