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
  const Kokkos::View<int*>& leading_factors_mask_data() const;

private:
  std::vector<double> factors;
  Kokkos::View<double*> d_factors;
  std::vector<int> leading_factors_mask;
  Kokkos::View<int*> d_leading_factors_mask;
};

#endif
