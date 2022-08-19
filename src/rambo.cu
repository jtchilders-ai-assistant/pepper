#include "device_event_data.cuh"
#include "event_data.h"
#include "rambo.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

// TODO: Remove commented out code in this file
// Define kernel for filling fixed momenta
/*
__global__ void d_fill_fixed_momenta(double* e, double* px, double* py,
                                     double* pz, double* fixed_momentum)
{
  const size_t tid {threadIdx.x + blockDim.x * blockIdx.x};
  e[tid] = fixed_momentum[blockIdx.x * 4 + 0];
  px[tid] = fixed_momentum[blockIdx.x * 4 + 1];
  py[tid] = fixed_momentum[blockIdx.x * 4 + 2];
  pz[tid] = fixed_momentum[blockIdx.x * 4 + 3];
}
*/

void Rambo::fill_fixed_momenta(Event_data& evt) const
{
  // Lay out fixed momenta contiguously in memory
  /*
  thrust::host_vector<double> h_fixed_momenta(fixed_momenta.size() * 4);
  for (size_t p {0}; p < fixed_momenta.size(); ++p) {
    for (int i {0}; i < 4; ++i) {
      h_fixed_momenta[p * 4 + i] = fixed_momenta[p][i];
    }
  }
  // Transfer fixed momenta to the device
  thrust::device_vector<double> d_fixed_momenta {h_fixed_momenta};
  d_fill_fixed_momenta<<<evt.n_ptcl(), evt.batch_size()>>>(
      thrust::raw_pointer_cast(&evt.d->e[0]),
      thrust::raw_pointer_cast(&evt.d->px[0]),
      thrust::raw_pointer_cast(&evt.d->py[0]),
      thrust::raw_pointer_cast(&evt.d->pz[0]),
      thrust::raw_pointer_cast(&d_fixed_momenta[0]));
  */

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
