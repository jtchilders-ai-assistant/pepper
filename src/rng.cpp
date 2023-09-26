#include "rng.h"
#include "event_handle.h"
#include "mpi.h"

KOKKOS_INLINE_FUNCTION int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}


void Rng::fill(Event_handle& evt)
{
#if !FORCE_HOST_RNG
  fill_d(evt.device._r);
#else
  fill_d(evt.host._r);
  evt.push_random_numbers_to_device();
#endif
}

#if !FORCE_HOST_RNG
Rng::Rng(int _seed_offset) : 
    random_pool(5489ULL + _seed_offset + Mpi::rank()),
    seed_offset(_seed_offset + Mpi::rank())
#else
Rng::Rng(int _seed_offset) : seed_offset (_seed_offset)
#endif
 { reset(); }

Rng::~Rng()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Rng}, fill_d_duration);
}

// It should be sufficient to use subsequent seeds, cf.
// http://dx.doi.org/10.5194/ars-12-75-2014
void Rng::reset() { 
  gen.seed(seed_offset + Mpi::rank());
}

double Rng::d() { return dis(gen); }
