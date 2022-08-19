#include "device_event_data.cuh"
#include "event_data.h"
#include "helicity_configurations.h"

void Device_event_data_deleter::operator()(Device_event_data* d)
{
  delete d;
}

Device_event_data::Device_event_data(int n_ptcl,
                                     const Helicity_settings& hel_settings,
                                     int n_perm, int batch_size)
{
  (void)n_perm;

  const int n_internal_states {(n_ptcl * (n_ptcl - 1)) / 2};
  const int n_external_states {n_ptcl};

  // TODO: Reduce duplication with Event_data::Event_data
  // Random numbers for sampling momenta
  int n_random_numbers {batch_size * (4 * (n_ptcl - 2))};
  // Optionally add one random number for helicity sampling
  if (hel_settings.treatment == Helicity_treatment::sampled)
    n_random_numbers++;
  r.resize(n_random_numbers, -1.0);

  e.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  px.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  py.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  pz.resize(batch_size * (n_internal_states + n_external_states), 0.0);

  x1.resize(batch_size, 1.0);
  x2.resize(batch_size, 1.0);
}
