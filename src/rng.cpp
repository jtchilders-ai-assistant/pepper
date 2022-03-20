#include "rng.h"
#include "event_data.h"

void fill_random_numbers(Event_data& evt)
{
  size_t size = evt.r.size() * evt.batch_size;
  for (size_t i {0}; i < size; ++i)
    evt.r[i] = std::rand() * 1.0 / RAND_MAX;
}
