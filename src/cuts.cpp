#include "cuts.h"
#include "config.h"
#include "cuda_utilities.h"
#include "cuts_kernel.h"
#include "event_data.h"
#include "kernel_macros.h"
#include "print.h"

Cuts::Cuts(double pT_min, double nu_max, double dR_min)
{
  detail::Cuts_data _data {pT_min, nu_max, dR_min};
#if CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&data, sizeof(detail::Cuts_data)));
  CUDA_CALL(cudaMemcpy(data, &_data, sizeof(detail::Cuts_data),
                       cudaMemcpyHostToDevice));
#else
  data = std::make_unique<detail::Cuts_data>(_data);
#endif
}

Cuts::~Cuts()
{
  CUDA_CALL(cudaFree(data));
  VERBOSE("Cuts loop duration: ", kernel_duration.count() * 1e-6, " s");
}

void Cuts::fill(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  RUN_KERNEL(cuts_kernel, evt, *data);
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}
