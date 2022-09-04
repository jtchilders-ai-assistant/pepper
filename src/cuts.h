#ifndef CUTS_H
#define CUTS_H

#include <vector>

class Event_data;

namespace detail {
  struct Cuts_data {
    double pT_min;
    double nu_max;
    double dR_min;
  };
}

struct Cuts {
  Cuts(double pT_min, double nu_max, double dR_min) : h {pT_min, nu_max, dR_min}
  {
  }

  void fill(Event_data&) const;

private:
  detail::Cuts_data h;
};

#endif
