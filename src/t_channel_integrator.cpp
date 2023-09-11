#include "t_channel_integrator.h"
#include "config.h"
#include "event_data.h"
#include "flavour_process.h"
#include "phase_space.h"
#include "print.h"
#include "settings.h"
#include "t_channel_kernel.h"
#include "utilities.h"

T_channel::T_channel(const Flavour_process& proc, const Settings& s)
  : Phase_space_generator {s.e_cms},
    n_ptcl {proc.n_ptcl()},
    vegas {n_random_numbers(), 100, 1}
{
  init_cuts(s.cuts);
  should_optimise = true;
  type = 1;

  // fill masses and et's
  for(int i{0}; i<n_ptcl; ++i) {
    const int p = std::abs(proc[i]);
    if(is_colour_charged(p)) {
      const double m = MASSES[p];
      const double et = std::max(m,s.cuts.pT_min);
      etmin.push_back(et);
      ms.push_back(m*m);
    } else {
      // This is probably not correct for ew particles
      type = 2;
      etmin.push_back(0);
      ms.push_back(0);
    }
  }
#if CUDA_FOUND
  cudaMalloc((void**)&d_ms, n_ptcl * sizeof(double));
  cudaMalloc((void**)&d_etmin, n_ptcl * sizeof(double));
  CUDA_CALL(cudaDeviceSynchronize());
  cudaMemcpy(d_ms, &ms[0], ms.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_etmin, &etmin[0], etmin.size() * sizeof(double),
             cudaMemcpyHostToDevice);
#endif
}

T_channel::~T_channel()
{
  CUDA_CALL(cudaFree(data));
  Timing::register_duration("Vegas mapping duration", vegas_map_duration);
  Timing::register_duration("Vegas weight generation duration",
                            vegas_weight_duration);
}

void T_channel::init_cuts(const detail::Cuts_data& _data)
{
#if CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&data, sizeof(detail::Cuts_data)));
  CUDA_CALL(cudaMemcpy(data, &_data, sizeof(detail::Cuts_data),
                       cudaMemcpyHostToDevice));
#else
  data = std::make_unique<detail::Cuts_data>(_data);
#endif
}

void T_channel::fill_momenta(Event_data& evt) const
{
  Timer timer;
  vegas.GeneratePoint(evt);
#if CUDA_FOUND
  CUDA_CALL(cudaDeviceSynchronize());
  RUN_KERNEL(t_channel_fill_momenta_kernel, evt, e_cms, d_etmin, d_ms, *data,
             type);
  CUDA_CALL(cudaDeviceSynchronize());
#else
  RUN_KERNEL(t_channel_fill_momenta_kernel, evt, e_cms, &etmin[0], &ms[0],
             *data, type);
#endif
  vegas_map_duration += timer.elapsed();
}

void T_channel::add_training_data(Event_data& evt)
{
#if !CUDA_FOUND
  vegas.AddPoint(evt);
#endif
}

void T_channel::optimise()
{
#if !CUDA_FOUND
  vegas.Optimize();
#endif
}

void T_channel::update_weights(Event_data& evt) const
{
  Timer timer;
  vegas.GenerateWeight(evt);
  CUDA_CALL(cudaDeviceSynchronize());
  vegas_weight_duration += timer.elapsed();
}

void T_channel::stop_optimisation()
{
  should_optimise = false;
#if !CUDA_FOUND
  vegas.WriteOut("vegas.txt");
#endif
}
