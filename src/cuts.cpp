// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "cuts.h"
#include "config.h"
#include "cuda_utilities.h"
#include "cuts_kernel.h"
#include "event_data.h"
#include "kernel_macros.h"
#include "timing.h"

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
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Phase_space, Task::Cuts},
                    kernel_duration);
}

void Cuts::fill(Event_data& evt) const
{
  Timer timer;
  RUN_KERNEL(cuts_kernel, evt, *data);
  CUDA_CALL(cudaDeviceSynchronize());
  kernel_duration += timer.elapsed();
}
