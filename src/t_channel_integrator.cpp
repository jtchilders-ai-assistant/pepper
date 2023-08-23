#include "phase_space.h"
#include "config.h"
#include "print.h"
#include "settings.h"
#include "utilities.h"
#include "t_channel_integrator.h"
#include "t_channel_kernel.h"

T_Channel::T_Channel(const Flavour_process& proc, const Settings& s)
  : Phase_space_generator {s.e_cms},
    n_ptcl {proc.n_ptcl()}
{
  init_cuts(s.cuts);
}

T_Channel::~T_Channel() {
  CUDA_CALL(cudaFree(data));
}

void T_Channel::init_cuts(const detail::Cuts_data& _data) {
#if CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&data, sizeof(detail::Cuts_data)));
  CUDA_CALL(cudaMemcpy(data, &_data, sizeof(detail::Cuts_data),
                       cudaMemcpyHostToDevice));
#else
  data = std::make_unique<detail::Cuts_data>(_data);
#endif
}

void T_Channel::fill_momenta(Event_data& evt) const {
  RUN_KERNEL(t_channel_fill_momenta_kernel, evt, e_cms, *data);
  CUDA_CALL(cudaDeviceSynchronize());
  return;
}


void T_Channel::update_weights(Event_data&) const {
  return;
}
