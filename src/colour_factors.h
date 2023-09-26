#ifndef PEPPER_COLOUR_FACTORS_H
#define PEPPER_COLOUR_FACTORS_H

#include "Kokkos_Core.hpp"
#include <memory>
#include <string>
#include <vector>

class Flavour_process;
struct Settings;

class Colour_factors {

public:
  Colour_factors(const Flavour_process&, int n_perm, const Settings&);
  const Kokkos::View<double*>& data() const;

  bool has_nonzero_leading_colour(int perm) const
  {
    return leading_factors[perm] != 0.0;
  }

private:
  std::vector<double> factors;
  Kokkos::View<double*> d_factors;
  std::vector<double> leading_factors;
};

#endif
