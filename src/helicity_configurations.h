#ifndef HELICITY_CONFIGURATIONS_H
#define HELICITY_CONFIGURATIONS_H

#include <vector>

enum class Helicity_mode { sampling, summing, cached_summing };
std::string to_string(Helicity_mode);
Helicity_mode to_helicity_mode(const std::string&);

class Event_data;

class Helicity_configurations {

public:
  Helicity_configurations(Helicity_mode m, int n_ptcl)
      : mode {m}, n_helicities {1 << n_ptcl}, active_helicities(n_helicities, 1)
  {
    reset();
  }

  void reset() { current = -1; }

  bool advance();

private:
  Helicity_mode mode;
  int n_helicities;
  int current;
  std::vector<int> active_helicities;
};

#endif
