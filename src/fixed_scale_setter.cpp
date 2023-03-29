#include "fixed_scale_setter.h"
#include "event_data.h"
#include "scale_setter_kernels.h"

Fixed_scale_setter::Fixed_scale_setter(double _mu2) : mu2 {_mu2} {}

void Fixed_scale_setter::fill_scales(Event_data& evt) const
{
  RUN_KERNEL(fixed_scale_setter_kernel, evt, mu2);
}
