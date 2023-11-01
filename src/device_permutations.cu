// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "device_permutations.cuh"
#include "permutations.h"

void Device_permutations_deleter::operator()(Device_permutations* d) { delete d; }

Device_permutations::Device_permutations(const Permutations& h)
{
  permutations = h.get();
  D_device_permutations data;
  data.perm_size = h.perm_size();
  data.permutations = thrust::raw_pointer_cast(&permutations[0]);
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(D_device_permutations)));
  CUDA_CALL(cudaMemcpy(d, &data, sizeof(D_device_permutations),
                       cudaMemcpyHostToDevice));
}
Device_permutations::~Device_permutations() { CUDA_CALL(cudaFree(d)); }
