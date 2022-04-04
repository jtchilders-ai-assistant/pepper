#ifndef MASSLESS_RAMBO_H
#define MASSLESS_RAMBO_H

#include "vec4.h"
#include <memory>
#include <vector>

class Event_data;

class Massless_rambo {

public:
  Massless_rambo(int _n, double _e_cms);
  void fill_momenta(Event_data&) const;
  void update_weights(Event_data&) const;
  double flux_factor() const;

  // This is only useful for testing purposes.
  void set_fixed_momenta(std::vector<Vec4> mom) { fixed_momenta = std::move(mom); }

private:
  void fill_fixed_momenta(Event_data&) const;
  int n;
  double e_cms;
  double gamma_product;
  std::vector<Vec4> fixed_momenta;
};

#endif
