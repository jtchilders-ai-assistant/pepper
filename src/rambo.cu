#include "device_event_data.cuh"
#include "event_data.h"
#include "mass_dresser_kernel.h"
#include "massless_rambo_kernel.h"
#include "rambo.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

Mass_dresser::~Mass_dresser()
{
  CUDA_CALL(cudaFree(d));
  VERBOSE("Mass dressing fill momenta loop duration: ", transform_momenta_duration.count() * 1e-6, " s");
  VERBOSE("Mass dressing update weights duration: ", update_weights_duration.count() * 1e-6, " s");
}

void Mass_dresser::initialise_device_data()
{
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(detail::Mass_dresser_data)));
  CUDA_CALL(cudaMemcpy(d, &h, sizeof(detail::Mass_dresser_data),
                       cudaMemcpyHostToDevice));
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
}

__global__ void d_massless_rambo_fill_momenta(D_device_event_data& evt,
                                              int offset,
                                              double e_cms)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  massless_rambo_fill_momenta_kernel(evt, i, e_cms);
}

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_massless_rambo_fill_momenta<<<256, evt.batch_size() / 256>>>(
      *evt.d->d, 0, e_cms);
  const int offset {256 * (evt.batch_size() / 256)};
  d_massless_rambo_fill_momenta<<<1, evt.batch_size() % 256>>>(
      *evt.d->d, offset, e_cms);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  fill_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

__global__ void d_massless_rambo_update_weights(D_device_event_data& evt,
                                                int offset, double e_cms)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  massless_rambo_update_weights_kernel(evt, i, e_cms);
}

void Massless_rambo::update_weights(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_massless_rambo_update_weights<<<256, evt.batch_size() / 256>>>(*evt.d->d, 0,
                                                                   e_cms);
  const int offset {256 * (evt.batch_size() / 256)};
  d_massless_rambo_update_weights<<<1, evt.batch_size() % 256>>>(*evt.d->d,
                                                                 offset, e_cms);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  update_weights_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

__global__ void d_mass_dresser_transform_momenta(D_device_event_data& evt,
                                                 int offset,
                                                 detail::Mass_dresser_data& d)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  mass_dresser_transform_momenta_kernel(evt, i, d);
}

void Mass_dresser::transform_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_mass_dresser_transform_momenta<<<256, evt.batch_size() / 256>>>(
      *evt.d->d, 0, *d);
  const int offset {256 * (evt.batch_size() / 256)};
  d_mass_dresser_transform_momenta<<<1, evt.batch_size() % 256>>>(
      *evt.d->d, offset, *d);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  transform_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

__global__ void d_mass_dresser_update_weights(D_device_event_data& evt,
                                              int offset,
                                              detail::Mass_dresser_data& d)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  mass_dresser_update_weights_kernel(evt, i, d);
}

void Mass_dresser::update_weights(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_mass_dresser_update_weights<<<256, evt.batch_size() / 256>>>(*evt.d->d, 0, *d);
  const int offset {256 * (evt.batch_size() / 256)};
  d_mass_dresser_update_weights<<<1, evt.batch_size() % 256>>>(*evt.d->d, offset, *d);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  update_weights_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}
