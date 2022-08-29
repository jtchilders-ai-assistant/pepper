#include "device_event_data.cuh"
#include "massless_rambo_kernel.h"
#include "event_data.h"
#include "rambo.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

// Define kernel for filling massless Rambo momenta
__global__ void d_massless_rambo_fill_momenta(D_device_event_data& evt,
                                              int offset, int n,
                                              double e_cms)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  massless_rambo_fill_momenta_kernel(evt, i, n, e_cms);
}

void Rambo::fill_fixed_momenta(Event_data& evt) const
{
  // Copy fixed momenta into device memory
  for (size_t p {0}; p < fixed_momenta.size(); ++p) {
    thrust::fill(evt.d->e.begin() + p * evt.batch_size(),
                 evt.d->e.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][0]);
    thrust::fill(evt.d->px.begin() + p * evt.batch_size(),
                 evt.d->px.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][1]);
    thrust::fill(evt.d->py.begin() + p * evt.batch_size(),
                 evt.d->py.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][2]);
    thrust::fill(evt.d->pz.begin() + p * evt.batch_size(),
                 evt.d->pz.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][3]);
  }

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  thrust::copy(evt.d->e.begin(), evt.d->e.end(), &evt.e(0, 0));
  thrust::copy(evt.d->px.begin(), evt.d->px.end(), &evt.px(0, 0));
  thrust::copy(evt.d->py.begin(), evt.d->py.end(), &evt.py(0, 0));
  thrust::copy(evt.d->pz.begin(), evt.d->pz.end(), &evt.pz(0, 0));
}

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_massless_rambo_fill_momenta<<<256, evt.batch_size() / 256>>>(
      *evt.d->d, 0, evt.n_ptcl(), e_cms);
  const int offset {256 * (evt.batch_size() / 256)};
  d_massless_rambo_fill_momenta<<<1, evt.batch_size() % 256>>>(
      *evt.d->d, offset, evt.n_ptcl(), e_cms);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  fill_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  thrust::copy(evt.d->e.begin(), evt.d->e.end(), &evt.e(0, 0));
  thrust::copy(evt.d->px.begin(), evt.d->px.end(), &evt.px(0, 0));
  thrust::copy(evt.d->py.begin(), evt.d->py.end(), &evt.py(0, 0));
  thrust::copy(evt.d->pz.begin(), evt.d->pz.end(), &evt.pz(0, 0));
}
