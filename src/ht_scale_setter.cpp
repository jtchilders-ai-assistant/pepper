#include "ht_scale_setter.h"
#include "event_data.h"
#include "scale_setter_kernels.h"

void Ht_scale_setter::fill_scales(Event_data& evt) const
{
  RUN_KERNEL(ht_scale_setter_kernel, evt);
}
