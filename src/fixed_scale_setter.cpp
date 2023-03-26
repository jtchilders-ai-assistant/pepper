#include "fixed_scale_setter.h"
#include "event_data.h"

Fixed_scale_setter::Fixed_scale_setter(double _mu2) : mu2 {_mu2} {}

void Fixed_scale_setter::fill_scales(Event_data& evt) const
{
  const int batch_size {evt.batch_size()};
  for (int i {0}; i < batch_size; ++i) {
    evt.mu2(i) = mu2;
  }
}
