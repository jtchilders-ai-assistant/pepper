// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "t_channel_integrator.h"
#include "citations.h"
#include "config.h"
#include "event_data.h"
#include "flavour_process.h"
#include "phase_space.h"
#include "print.h"
#include "settings.h"
#include "t_channel_kernel.h"
#include "utilities.h"
#include "phase_space_manipulator.h"

T_channel::T_channel(const Flavour_process& proc, const Settings& s)
  : Phase_space_generator {s.e_cms},
    n_ptcl {proc.n_ptcl()},
    vegas {n_random_numbers(), 100, 1}
{
  Citations::register_citation("Chili", "Bothmann:2023siu");

  init_cuts(s.cuts);
  should_optimise = true;
  type = 1;
  if (s.phase_space_settings.bias != "None") {
    should_bias_phase_space = true;
    biaser =
        std::move(create_phase_space_manipulator(s.phase_space_settings.bias));
  }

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

void T_channel::fill_momenta_and_weights(Event_data& evt) const
{
  vegas.GeneratePoint(evt);
#if CUDA_FOUND
  CUDA_CALL(cudaDeviceSynchronize());
  RUN_KERNEL(t_channel_fill_momenta_and_weights_kernel, evt, e_cms, d_etmin,
             d_ms, *data, type);
  CUDA_CALL(cudaDeviceSynchronize());
#else
  RUN_KERNEL(t_channel_fill_momenta_and_weights_kernel, evt, e_cms, &etmin[0],
             &ms[0], *data, type);
#endif

  if(should_bias_phase_space)
    biaser->fill_biasing_factor(evt);
}

void T_channel::add_training_data(Event_data& evt)
{
  vegas.AddPoint(evt);
}

void T_channel::optimise()
{
  vegas.Optimize();
}

void T_channel::update_weights(Event_data& evt) const
{
  vegas.GenerateWeight(evt);
  CUDA_CALL(cudaDeviceSynchronize());
}

void T_channel::stop_optimisation()
{
  should_optimise = false;
}
