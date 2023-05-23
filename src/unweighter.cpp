#include "unweighter.h"
#include "event_data.h"
#include "unweight_kernel.h"

void Unweighter::unweight(Event_handle& evt) const
{
  if (w_max <= 0.0)
    return;
  const auto& _w_max = w_max;
  RUN_TEST2_KERNEL(unweight_kernel, evt, _w_max);
}
