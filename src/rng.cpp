#include "rng.h"
#include "event_data.h"

void init_random_seed() { std::srand(0); }

double rd() { return std::rand() * 1.0 / RAND_MAX; }

int ri(int min, int max)
{
  double diff = max - min;
  return (int)((diff + 1.0) * rd()) + min;
}

void fill_random_numbers(Event_data& evt)
{
  size_t size = evt.r().size();
  for (size_t i {0}; i < size; ++i)
    evt.r()[i] = rd();
}
