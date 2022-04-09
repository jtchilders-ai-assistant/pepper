#ifndef HELICITY_CONFIGURATIONS_H
#define HELICITY_CONFIGURATIONS_H

#include "helicity.h"
#include <vector>

enum class Helicity_mode { sampling, summing, cached_summing, fixed };
std::string to_string(Helicity_mode);
Helicity_mode to_helicity_mode(const std::string&);

class Event_data;
class Melia_permutations;
class Process;

class Helicity_configurations {

public:
  Helicity_configurations(Helicity_mode m, const std::string& fixed_helicities,
                          const Melia_permutations& perm, int n_ptcl);

  Helicity_mode mode() const { return _mode; };
  int current(Event_data& evt, int evt_idx) const
  {
    return resolve_current(evt, evt_idx);
  }

  int enabled(int idx) { return active_helicities[idx]; };
  void set_enabled(int idx, bool enabled);

  void reset() { _current = -1; }
  bool advance();

  Helicity helicity(const Event_data&, int evt_idx, int ptcl_idx) const;

  void precalculate_all_external_states(Event_data&, const Process&) const;
  void precalculate_external_states(Event_data&, const Process&) const;

  int n_active_helicities() const
  {
    return _n_helicities - n_inactive_helicities;
  }
  int n_helicities() const { return _n_helicities; }

  void debug_current(const Event_data& evt, int evt_idx) const;
  void debug_enabled_helicities(const Event_data& evt) const;

private:
  void
  construct_external_state(Event_data&, const Process&,
                           Helicity fixed_helicity = Helicity::unset) const;
  int resolve_current(const Event_data&, int evt_idx) const;
  Helicity helicity(int conf_idx, int ptcl_idx) const;
  Helicity_mode _mode;
  int _n_helicities;
  int _current;
  int fixed_current;
  std::vector<int> active_helicities;
  int n_inactive_helicities;
};

#endif
