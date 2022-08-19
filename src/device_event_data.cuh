#ifndef DEVICE_EVENT_DATA_H
#define DEVICE_EVENT_DATA_H

#include <thrust/device_vector.h>

struct Helicity_settings;

struct Device_event_data {
  Device_event_data(int n_ptcl, const Helicity_settings& hel_settings,
                    int n_perm, int batch_size = 1);

  thrust::device_vector<double> r;
  thrust::device_vector<double> e, px, py, pz;
  thrust::device_vector<double> x1, x2;
};
#endif
