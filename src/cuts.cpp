#include "cuts.h"
#include "cuts_kernel.h"
#include "event_data.h"

void Cuts::fill(Event_data& evt) const
{
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {
    cuts_kernel(evt, i, h);
  }
}
