#ifndef DEVICE_COLOUR_FACTORS_DATA_CUH
#define DEVICE_COLOUR_FACTORS_DATA_CUH

#include "config.h"

#if CUDA_FOUND

#include "cuda_utilities.h"

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_vector.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

struct Device_colour_factors_data {
  thrust::device_vector<double> factors;
  thrust::device_vector<int> leading_factors_mask;
};

#endif

#endif
