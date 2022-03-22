#ifndef CUTS_H
#define CUTS_H

#include <vector>

class Event_data;

struct Cuts {
  Cuts(int _n_ptcl, double _pT_min, double _nu_max, double _dR_min)
      : n_ptcl {_n_ptcl}, pT_min {_pT_min}, nu_max {_nu_max}, dR_min {_dR_min},
        y(_n_ptcl - 2), phi(_n_ptcl - 2)
  {
  }

  int n_ptcl;
  double pT_min;
  double nu_max;
  double dR_min;

  int apply(Event_data&) const;

private:
  mutable std::vector<double> y;
  mutable std::vector<double> phi;
};

#endif
