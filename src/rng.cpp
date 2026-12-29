// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "rng.h"

#include "event_handle.h"
#include "mpi.h"

KOKKOS_INLINE_FUNCTION int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}


void Rng::fill(Event_handle& evt, bool reset_weights)
{
#if !FORCE_HOST_RNG
  fill_d(evt.device._r,
         reset_weights ? evt.device.w.data() : nullptr,
         reset_weights ? evt.device.ps_w.data() : nullptr,
         static_cast<std::size_t>(evt.h.batch_size));
#else
  fill_d(evt.h._r,
         reset_weights ? evt.h.w.data() : nullptr,
         reset_weights ? evt.h.ps_w.data() : nullptr,
         static_cast<std::size_t>(evt.h.batch_size));
  evt.push_random_numbers_to_device();
  if (reset_weights) {
    evt.push_weights_to_device();
    evt.push_phase_space_weights_to_device();
  }
#endif
}

Rng::Rng(const Settings& s)
    :
#if !FORCE_HOST_RNG
      ensure_deterministic_generation {
          s.deterministic_random_numbers_on_cuda_enabled},
#endif
      seed_offset(s.seed_offset + Mpi::rank())
{
  reset();
}

Rng::~Rng()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Rng}, fill_d_duration);
}

// It should be sufficient to use subsequent seeds, cf.
// http://dx.doi.org/10.5194/ars-12-75-2014
void Rng::reset() { 
  gen.seed(seed_offset);
#if !FORCE_HOST_RNG
  random_pool = Kokkos::Random_XorShift64_Pool<>(seed_offset);
  if (ensure_deterministic_generation) {
    Kokkos::Experimental::UniqueToken<> token;
    random_pool = Kokkos::Random_XorShift64_Pool<>(seed_offset, token.size());
  }
#endif
}

double Rng::d() { return dis(gen); }
