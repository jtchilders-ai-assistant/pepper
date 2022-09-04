#ifndef CUTS_H
#define CUTS_H

#include <vector>

class Event_data;

struct Cuts {
  Cuts(double _pT_min, double _nu_max, double _dR_min)
      : pT_min {_pT_min}, nu_max {_nu_max}, dR_min {_dR_min}
  {
  }

  double pT_min;
  double nu_max;
  double dR_min;

  int fill(Event_data&) const;
};

#endif
