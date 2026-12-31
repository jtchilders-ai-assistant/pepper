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

#if !FORCE_HOST_RNG
// Helper function to construct a random pool in various Kokkos versions
// See https://github.com/kokkos/kokkos/issues/8497#issuecomment-3357185800
template <typename ExecSpace = Kokkos::DefaultExecutionSpace>
auto create_random_pool(const std::uint64_t seed, const int num_states)
{
  using Pool = Kokkos::Random_XorShift64_Pool<ExecSpace>;

  if constexpr (std::is_constructible_v<Pool, std::uint64_t, std::uint64_t>) {
    return Pool(seed, num_states);
  }
  else {
    Pool pool {};
    pool.init(seed, num_states);
    return pool;
  }
}
#endif

void Rng::fill(Event_handle& evt)
{
#if !FORCE_HOST_RNG
  fill_d(evt.device.r);
#else
  fill_d(evt.h.r);
#endif

  if (evt.h.helicity_treatment == Pepper::Helicity_treatment::sampled) {
    const auto range = std::make_pair(0, evt.h.n_helicity_blocks);
#if !FORCE_HOST_RNG
    fill_d(Kokkos::subview(evt.device.r_hel, range));
#else
    fill_d(Kokkos::subview(evt.h.r_hel, range));
#endif
  }

#if FORCE_HOST_RNG
  evt.push_random_numbers_to_device();
#endif
}

Rng::Rng(const Settings& s)
    :
#if !FORCE_HOST_RNG
      ensure_deterministic_generation {s.deterministic_random_numbers_enabled},
#endif
      seed_offset(s.seed_offset + Mpi::rank())
{
  reset(Rng_stage::warmup);
}

Rng::~Rng()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Rng}, fill_d_duration);
}

// Separates the trials stream from the event streams. Deliberately a large
// arbitrary constant (the golden-ratio one used for hashing) and not a small
// increment: consecutive seed offsets are already spoken for, being handed out
// one per MPI rank and one block per Pepper::Process, so seed_offset + 1 is
// some other rank's seed. Without this the two streams would only differ
// because gen and trials_gen happen to be different engine types, which is not
// a property anything enforces.
constexpr std::mt19937::result_type trials_seed_offset {0x9E3779B9};

// Separates the event generation from the warmup, again with a large arbitrary
// constant.
constexpr std::uint64_t generation_seed_offset {0xD1B54A32D192ED03};

// It should be sufficient to use subsequent seeds, cf.
// http://dx.doi.org/10.5194/ars-12-75-2014
void Rng::reset(Rng_stage stage) {
  std::uint64_t seed {static_cast<std::uint64_t>(seed_offset)};
  if (stage == Rng_stage::generation)
    seed += generation_seed_offset;
  gen.seed(seed);
  trials_gen.seed(static_cast<std::mt19937::result_type>(seed_offset) +
                  trials_seed_offset);
#if !FORCE_HOST_RNG
  if (ensure_deterministic_generation) {
    Kokkos::Experimental::UniqueToken<> token;
    random_pool = create_random_pool<>(seed, token.size());
  } else {
    random_pool = Kokkos::Random_XorShift64_Pool<>(seed);
  }
#endif
}

double Rng::d() { return dis(gen); }
