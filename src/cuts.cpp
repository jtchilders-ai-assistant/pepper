#include "config.h"
#include "cuts.h"
#include "cuts_kernel.h"
#include "event_data.h"
#include "print.h"

#if !CUDA_FOUND

Cuts::~Cuts()
{
  VERBOSE("Cuts loop duration: ", kernel_duration.count() * 1e-6, " s");
}

void Cuts::initialise_device_data() {}

void Cuts::fill(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {
    cuts_kernel(evt, i, h);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  kernel_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_weights_from_device();
}

#endif
