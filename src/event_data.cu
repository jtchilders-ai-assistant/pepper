#include "config.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "rng.h"

void Event_data::initialise_device_data(const Helicity_settings& hel_settings)
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_event_data{h.n_ptcl, hel_settings, h.n_perm, h.batch_size});
}

void Event_data::copy_device_data(const Event_data& evt)
{
  d.reset(new Device_event_data{*evt.d});
}

void Event_data::fill_r()
{
  rng.fill_d(d->r);
  thrust::copy(d->r.begin(), d->r.end(), h.r.begin());
}
