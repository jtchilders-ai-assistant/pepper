#ifndef HELICITY_CONFIGURATIONS_H
#define HELICITY_CONFIGURATIONS_H

#include "helicity.h"
#include <vector>

enum class Helicity_mode { sampling, summing, cached_summing, fixed };
std::string to_string(Helicity_mode);
Helicity_mode to_helicity_mode(const std::string&);

class Event_data;
class Process;

class Helicity_configurations {

public:
  Helicity_configurations(Helicity_mode m, const std::string& fixed_helicities,
                          int n_ptcl)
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
    reset();
  }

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
