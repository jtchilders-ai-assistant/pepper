#ifndef PEPPER_COLOUR_FACTORS_H
#define PEPPER_COLOUR_FACTORS_H

#include "cuda_utilities.h"
#include "Kokkos_Core.hpp"
#include <memory>
#include <string>
#include <vector>

// #if CUDA_FOUND
// // see notes on Device_event_data_deleter in event_data.h on why the following
// // is necessary
// class Device_colour_factors_data;
// struct Device_colour_factors_data_deleter
// {
//   void operator()(Device_colour_factors_data*);
// };
// #endif

class Flavour_process;
struct Settings;

class Colour_factors {

public:
  Colour_factors(const Flavour_process&, int n_perm, const Settings&);
  const Kokkos::View<double*>& data() const;

private:
  std::vector<double> factors;
  Kokkos::View<double*> d_factors;
// #if CUDA_FOUND
//   std::unique_ptr<Device_colour_factors_data,
//                   Device_colour_factors_data_deleter> d;
// #endif
};

#endif
