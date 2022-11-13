#ifndef BG2_MASSLESS_RAMBO_H
#define BG2_MASSLESS_RAMBO_H

#include "config.h"
#include "print.h"
#include "vec4.h"
#include <chrono>
#include <memory>
#include <vector>

class Event_data;
class Process;

class Massless_rambo {

public:
  Massless_rambo(double _e_cms) : e_cms {_e_cms} {}
  ~Massless_rambo()
  {
    VERBOSE("Massless Rambo fill momenta loop duration: ", fill_momenta_duration.count() * 1e-6, " s");
    VERBOSE("Massless Rambo update weights loop duration: ", update_weights_duration.count() * 1e-6, " s");
  }

  void fill_momenta(Event_data&) const;
  void update_weights(Event_data&) const;

private:
  double e_cms;
  mutable std::chrono::microseconds fill_momenta_duration {0};
  mutable std::chrono::microseconds update_weights_duration {0};
};

namespace detail {
  struct Mass_dresser_data {
    double e_cms;
    int itmax {6};
    double chi_start;
    double accuracy;
  };
}

class Mass_dresser {

public:
  Mass_dresser(Process&, double e_cms);
  ~Mass_dresser();
  void transform_momenta(Event_data&) const;
  void update_weights(Event_data&) const;

private:

#if CUDA_FOUND
  detail::Mass_dresser_data* data;
#else
  std::unique_ptr<detail::Mass_dresser_data> data;
#endif

  mutable std::chrono::microseconds transform_momenta_duration {0};
  mutable std::chrono::microseconds update_weights_duration {0};
};

class Rambo {

public:
  Rambo(Process&, double e_cms);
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
