#ifndef PEPPER_COLOUR_FACTORS_H
#define PEPPER_COLOUR_FACTORS_H

#include "cuda_utilities.h"
#include <memory>
#include <string>
#include <vector>

#if CUDA_FOUND
// see notes on Device_event_data_deleter in event_data.h on why the following
// is necessary
class Device_colour_factors_data;
struct Device_colour_factors_data_deleter
{
  void operator()(Device_colour_factors_data*);
};
#endif

class Flavour_process;
struct Settings;

class Colour_factors {

public:
  Colour_factors(const Flavour_process&, int n_perm, const Settings&);
  const double* data() const;

  bool has_nonzero_leading_colour(int perm) const
  {
    return leading_factors[perm] != 0.0;
  }

private:
  std::vector<double> factors;
  std::vector<double> leading_factors;
#if CUDA_FOUND
  std::unique_ptr<Device_colour_factors_data,
                  Device_colour_factors_data_deleter> d;
#endif
};

#endif
