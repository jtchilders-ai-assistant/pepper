#ifndef BG_COLOUR_FACTORS_H
#define BG_COLOUR_FACTORS_H

#include "cuda_utilities.h"
#include <string>
#include <vector>

#if CUDA_FOUND
#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
//#pragma nv_diag_suppress = shadow
#include <thrust/device_vector.h>
//#pragma nv_diag_default = shadow
BG2_SUPPRESS_COMMON_WARNINGS_POP
#endif

struct Settings;

class Colour_factors {

public:
  Colour_factors(const std::string& qcd_only_proc_uid, int n_perm,
                 const Settings&);
  double operator[](int i) const { return factors[i]; }
  double& operator[](int i) { return factors[i]; }
  const double* data() const {
#if CUDA_FOUND
    return thrust::raw_pointer_cast(&d_factors[0]);
#else
    return &factors[0];
#endif
  }

private:
  std::vector<double> factors;
#if CUDA_FOUND
  thrust::device_vector<double> d_factors;
#endif
};

#endif
