#ifndef DEVICE_EVENT_DATA_H
#define DEVICE_EVENT_DATA_H

#include "cuda_utilities.h"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

struct Helicity_settings;

struct Device_event_data {
  Device_event_data(int n_ptcl, const Helicity_settings& hel_settings,
                    int n_perm, int batch_size = 1);

  void synchronise_on_device_data();

  int batch_size;
  int n_ptcl;
  thrust::device_vector<double> r;
  thrust::device_vector<double> e, px, py, pz;
  thrust::device_vector<double> x1, x2;
};

struct D_device_event_data {
  int batch_size;
  int n_ptcl;
  double *_r;

  CUDA_CALLABLE double r(int evt, int i) const { return _r[i * batch_size + evt]; }

  // Convenience methods to pick the appropriate random number for each purpose.
  CUDA_CALLABLE double r_mom(int evt, int p, int c) const { return r(evt, (p - 2) * 4 + c); }
  CUDA_CALLABLE double r_hel() const { return r(0, (n_ptcl - 2) * 4); }

};

__constant__ D_device_event_data d_evt;

#endif
