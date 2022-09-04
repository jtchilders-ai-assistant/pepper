#include "cuts.h"
#include "cuts_kernel.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "print.h"

Cuts::~Cuts()
{
  CUDA_CALL(cudaFree(d));
  VERBOSE("Cuts loop duration: ", kernel_duration.count() * 1e-6, " s");
}

void Cuts::initialise_device_data()
{
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(detail::Cuts_data)));
  CUDA_CALL(
      cudaMemcpy(d, &h, sizeof(detail::Cuts_data), cudaMemcpyHostToDevice));
}

__global__ void d_fill(D_device_event_data& evt, int offset,
                       detail::Cuts_data& d)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  cuts_kernel(evt, i, d);
}

void Cuts::fill(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_fill<<<256, evt.batch_size() / 256>>>(*evt.d->d, 0, *d);
  const int offset {256 * (evt.batch_size() / 256)};
  d_fill<<<1, evt.batch_size() % 256>>>(*evt.d->d, offset, *d);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_weights_from_device();
}
