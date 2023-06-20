#include "rng.h"
#include "event_handle.h"
#include "mpi.h"

KOKKOS_INLINE_FUNCTION int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !PEPPER_CUDA_FOUND

void Rng::fill(Event_handle& evt)
{
  fill_d(evt.host._r);
  evt.push_random_numbers_to_device();
}

#endif

#if !PEPPER_CUDA_FOUND || FORCE_HOST_RNG

Rng::Rng(int _seed_offset) : seed_offset {_seed_offset} { reset(); }

Rng::~Rng()
{
  Timing::register_duration("Random number generation", fill_d_duration);
}

// It should be sufficient to use subsequent seeds, cf.
// http://dx.doi.org/10.5194/ars-12-75-2014
void Rng::reset() { gen.seed(5489ULL + seed_offset + Mpi::rank()); }

#endif

double Rng::d() { return dis(gen); }
