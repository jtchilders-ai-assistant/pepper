#ifndef BG2_HELICITY_CONFIGURATIONS_H
#define BG2_HELICITY_CONFIGURATIONS_H

#include "bitmask/bitmask.h"
#include "helicity.h"
#include "sm.h"
#include <vector>
#include <chrono>

enum class Helicity_treatment {
  sampled,
  summed,
  fixed
};
std::string to_string(Helicity_treatment);

enum class Helicity_summing_option {
  simple = 0,
  cached = 1<<1,
  parity_symmetric = 1<<2
};
BITMASK_DEFINE_MAX_ELEMENT(Helicity_summing_option, parity_symmetric)
using Helicity_summing_options = bitmask::bitmask<Helicity_summing_option>;
Helicity_summing_options to_helicity_summing_options(const std::string&);

struct Helicity_settings {
  Helicity_treatment treatment {Helicity_treatment::sampled};
  Helicity_summing_options summing_options {Helicity_summing_option::simple};
  std::string fixed_helicities {""};
  bool cached_summing() const
  {
    return (treatment == Helicity_treatment::summed) &&
           (summing_options & Helicity_summing_option::cached);
  }
  bool parity_symmetric_summing() const
  {
    return (treatment == Helicity_treatment::summed) &&
           (summing_options & Helicity_summing_option::parity_symmetric);
  }
};

class Event_data;
class Permutations;
class Process;

class Helicity_configurations {

public:
  Helicity_configurations(const Helicity_settings& m,
                          const Permutations& perm, int n_ptcl);
  ~Helicity_configurations();

  const Helicity_settings& settings() const { return _settings; };

  int enabled(int idx) { return active_helicities[idx]; };
  void set_enabled(int idx, bool enabled);
  void set_active_helicities(Event_data&);

  void reset(Event_data&);
  bool advance(Event_data&);

  void precalculate_all_external_states(Event_data&, const Process&) const;
  void precalculate_external_states(Event_data&, const Process&) const;

  int n_active_helicities() const
  {
    return _n_helicities - n_inactive_helicities;
  }
  int n_helicities() const { return _n_helicities; }
  double sampling_factor() const;

  void debug_current(const Event_data& evt) const;
  void debug_enabled_helicities(const Event_data& evt) const;

private:
  void construct_external_state(Event_data&, const Process&,
                                Helicity helicity = Helicity::unset) const;
  Helicity_settings _settings;
  int _n_helicities;
  int fixed_current;
  std::vector<int> active_helicities;
  int n_inactive_helicities;
  bool did_sample_helicities;
  mutable std::chrono::microseconds kernel_duration {0};
};

#endif
