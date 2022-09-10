#include "device_event_data.cuh"
#include "event_data.h"
#include "helicity_configurations.h"
#include "helicity_configurations_kernel.h"

__global__ void d_construct_external_state(D_device_event_data& evt, int offset,
                                           int p, Ptcl_num ptcl,
                                           Helicity storage_helicity,
                                           Helicity physics_helicity)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  construct_external_state_kernel(evt, i, p, ptcl, storage_helicity,
                                  physics_helicity);
}

void Helicity_configurations::construct_external_state(
    Event_data& evt, int p, Ptcl_num ptcl, Helicity storage_helicity,
    Helicity physics_helicity) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_construct_external_state<<<256, evt.batch_size() / 256>>>(
      *evt.d->d, 0, p, ptcl, storage_helicity, physics_helicity);
  const int offset {256 * (evt.batch_size() / 256)};
  d_construct_external_state<<<1, evt.batch_size() % 256>>>(
      *evt.d->d, offset, p, ptcl, storage_helicity, physics_helicity);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}
