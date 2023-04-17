#ifndef DEVICE_PERMUTATIONS_CUH
#define DEVICE_PERMUTATIONS_CUH

#include "config.h"

#if PEPPER_CUDA_FOUND

#include "cuda_utilities.h"

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_vector.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

class Permutations;
struct D_device_permutations;

class Device_permutations {

public:
  Device_permutations(const Permutations&);
  ~Device_permutations();
  D_device_permutations* d;

private:
  thrust::device_vector<int> permutations;

  };

struct D_device_permutations {
  int perm_size {0};
  int* permutations;
  KOKKOS_INLINE_FUNCTION
  int get(int perm_idx, int inner_idx) const
  {
    return permutations[perm_size * perm_idx + inner_idx];
  }
  KOKKOS_INLINE_FUNCTION
  int get_final() const
  {
    // With our conventions, the index of the "final" current is not affected
    // by permutations.
    return get(0, 0);
  }
};

#endif

#endif
