#include "cuts.h"
#include "config.h"
#include "cuda_utilities.h"
#include "cuts_kernel.h"
#include "event_data.h"
#include "kernel_macros.h"
#include "timing.h"

Cuts::Cuts(double pT_min, double nu_max, double dR_min, double e_cms,
           double ll_m_min, double ll_m_max)
    : Cuts::Cuts(
          detail::Cuts_data {pT_min, nu_max, dR_min, e_cms, ll_m_min, ll_m_max})
{
}

Cuts::Cuts(detail::Cuts_data _data)
{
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
  Timing::register_duration("Phase-space cuts", kernel_duration);
}

void Cuts::fill(Event_data& evt) const
{
  Timer timer;
  RUN_KERNEL(cuts_kernel, evt, *data);
  CUDA_CALL(cudaDeviceSynchronize());
  kernel_duration += timer.elapsed();
}
