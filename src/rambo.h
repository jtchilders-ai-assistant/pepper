#ifndef MASSLESS_RAMBO_H
#define MASSLESS_RAMBO_H

#include "vec4.h"
#include <memory>
#include <vector>

class Event_data;

namespace {
class Massless_rambo {

public:
  Massless_rambo(int _n, double _e_cms);
  void fill_momenta(Event_data&) const;
  void update_weights(Event_data&) const;

private:
  int n;
  double e_cms;
  double gamma_product;
};

class Mass_dresser {

public:
  Mass_dresser(int _n, double _e_cms, const std::vector<double>& masses);
  void transform_momenta(Event_data&) const;
  void update_weights(Event_data&) const;

private:
  int n;
  double e_cms;
  int itmax {6};
  double accuracy;
  std::vector<double> masses;
  mutable std::vector<double> energies;
};
} // namespace

class Rambo {

public:
  Rambo(int n, double e_cms, const std::vector<double>& masses = {});
  void fill_momenta(Event_data&) const;
  void update_weights(Event_data&) const;
  double flux_factor() const { return _flux_factor; };

  // This is only useful for testing purposes.
  void set_fixed_momenta(std::vector<Vec4> mom)
  {
    fixed_momenta = std::move(mom);
  }

private:
  void fill_fixed_momenta(Event_data&) const;
  Massless_rambo massless_rambo;
  Mass_dresser mass_dresser;
  bool is_massive_case;
  double _flux_factor;
  std::vector<Vec4> fixed_momenta;
};

#endif
