#include "device_permutations.cuh"
#include "permutations.h"

void Device_permutations_deleter::operator()(Device_permutations* d) { delete d; }

Device_permutations::Device_permutations(const Permutations& h)
{
  permutations = h.get();
  D_device_permutations data;
  data.perm_size = h.perm_size();
  data.permutations = thrust::raw_pointer_cast(&permutations[0]);
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(D_device_permutations)));
  CUDA_CALL(cudaMemcpy(d, &data, sizeof(D_device_permutations),
                       cudaMemcpyHostToDevice));
}
Device_permutations::~Device_permutations() { CUDA_CALL(cudaFree(d)); }
