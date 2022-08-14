#include "config.h"
#include "rng.h"
#include "event_data.h"

double rd() { return std::rand() * 1.0 / RAND_MAX; }

int ri(int min, int max)
{
  double diff = max - min;
  return (int)((diff + 1.0) * rd()) + min;
}

#if !CUDA_FOUND

void init_random_seed() { std::srand(0); }

void fill_random_numbers(Event_data& evt)
{
  size_t size = evt.r().size();
  //for (size_t i {0}; i < size; ++i)
  //  evt.r()[i] = rd();

  // TODO: Reinstate the above fill variant, which is more efficient.  The
  // temporary method below is designed for direct comparisons with BlockGen v1
  // irrespective of the batch size.
  int batch_size = evt.batch_size();
  int n_batches = size / batch_size;
  for (int i {0}; i < batch_size; i++) {
    for (int b {0}; b < n_batches; b++) {
      evt.r()[b * batch_size + i] = rd();
    }
  }
}

#endif
