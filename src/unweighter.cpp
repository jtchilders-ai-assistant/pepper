#include "unweighter.h"
#include "event_data.h"
#include "unweight_kernel.h"

void Unweighter::unweight(Event_data& evt) const
{
  if (w_max <= 0.0)
    return;

  RUN_KERNEL(unweight_kernel, evt, w_max, weight_factor);
}
