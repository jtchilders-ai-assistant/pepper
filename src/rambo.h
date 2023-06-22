#ifndef PEPPER_MASSLESS_RAMBO_H
#define PEPPER_MASSLESS_RAMBO_H

#include "Kokkos_Core.hpp"
#include "phase_space.h"
#include "timing.h"

class Massless_rambo : public Phase_space_generator {

public:
  Massless_rambo(const Flavour_process&, double e_cms);
  ~Massless_rambo()
  {
    Timing::register_duration("Rambo massless momenta contruction",
                              fill_momenta_duration);
    Timing::register_duration("Rambo massless weight update",
                              update_weights_duration);
  }
  void fill_momenta (Event_handle &) const override;
  void update_weights (Event_handle &) const override;
  int n_random_numbers() const override { return 4 * (_n_ptcl - 2); }

private:
  int _n_ptcl;
  mutable double fill_momenta_duration {0};
  mutable double update_weights_duration {0};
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
  Mass_dresser(const Flavour_process&, double e_cms);
  ~Mass_dresser();
  void transform_momenta(Event_handle&) const;
  void update_weights(Event_handle&) const;

private:
  Kokkos::View<detail::Mass_dresser_data> d_data;
  Kokkos::View<detail::Mass_dresser_data,Kokkos::HostSpace> h_data;

  mutable double transform_momenta_duration {0};
  mutable double update_weights_duration {0};
};

class Rambo : public Phase_space_generator {

public:
  Rambo(const Flavour_process&, double e_cms);

  void fill_momenta (Event_handle &) const override;
  void update_weights (Event_handle &) const override;

  // This is only useful for testing purposes.
  void set_fixed_momenta(std::vector<Vec4> mom) override
  {
    fixed_momenta = std::move(mom);
  }

  int n_random_numbers() const override
  {
    return massless_rambo.n_random_numbers();
  }

private:
  void fill_fixed_momenta(Event_handle&) const;
  Massless_rambo massless_rambo;
  Mass_dresser mass_dresser;
  bool is_massive_case;
  std::vector<Vec4> fixed_momenta;
};

#endif
