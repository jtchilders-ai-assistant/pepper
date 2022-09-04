#ifndef DEVICE_EVENT_DATA_H
#define DEVICE_EVENT_DATA_H

#include "cuda_utilities.h"
#include "process.h"
#include "sm.h"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

struct Helicity_settings;
struct D_device_event_data;

struct Device_event_data {
  Device_event_data(const Process&, const Helicity_settings&,
                    int n_perm, int batch_size = 1);
  ~Device_event_data();

  thrust::device_vector<double> w;
  thrust::device_vector<double> r;
  thrust::device_vector<double> e, px, py, pz;
  thrust::device_vector<double> x1, x2;
  thrust::device_vector<double> y, phi;
  thrust::device_vector<Ptcl_num> ptcl;
  thrust::device_vector<double> me2;

  D_device_event_data* d;
};

struct D_device_event_data {
  int batch_size;
  int _n_ptcl;
  double* _w;
  double* _r;
  double* _e;
  double* _px;
  double* _py;
  double* _pz;
  double* _x1;
  double* _x2;
  double* _y;
  double* _phi;
  Ptcl_num* _ptcl;
  double* _me2;

  CUDA_CALLABLE int n_ptcl() const { return _n_ptcl; }

  CUDA_CALLABLE double& w(int evt) { return _w[evt]; }
  CUDA_CALLABLE double w(int evt) const { return _w[evt]; }

  CUDA_CALLABLE double r(int evt, int i) const { return _r[i * batch_size + evt]; }

  // Convenience methods to pick the appropriate random number for each purpose.
  CUDA_CALLABLE double r_mom(int evt, int p, int c) const { return r(evt, (p - 2) * 4 + c); }
  CUDA_CALLABLE double r_hel() const { return r(0, (_n_ptcl - 2) * 4); }

  CUDA_CALLABLE double& e(int evt, int ptcl) { return _e[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double e(int evt, int ptcl) const { return _e[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& px(int evt, int ptcl) { return _px[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double px(int evt, int ptcl) const { return _px[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& py(int evt, int ptcl) { return _py[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double py(int evt, int ptcl) const { return _py[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& pz(int evt, int ptcl) { return _pz[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double pz(int evt, int ptcl) const { return _pz[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& x1(int evt) { return _x1[evt]; }
  CUDA_CALLABLE double x1(int evt) const { return _x1[evt]; }

  CUDA_CALLABLE double& x2(int evt) { return _x2[evt]; }
  CUDA_CALLABLE double x2(int evt) const { return _x2[evt]; }

  CUDA_CALLABLE double& y(int evt, int ptcl) { return _y[(ptcl - 2) * batch_size + evt]; }
  CUDA_CALLABLE double y(int evt, int ptcl) const { return _y[(ptcl - 2) * batch_size + evt]; }

  CUDA_CALLABLE double& phi(int evt, int ptcl) { return _phi[(ptcl - 2) * batch_size + evt]; }
  CUDA_CALLABLE double phi(int evt, int ptcl) const { return _phi[(ptcl - 2) * batch_size + evt]; }

  CUDA_CALLABLE Ptcl_num& ptcl(int p) { return _ptcl[p]; }
  CUDA_CALLABLE Ptcl_num ptcl(int p) const { return _ptcl[p]; }

  CUDA_CALLABLE double& me2(int evt) { return _me2[evt]; }
  CUDA_CALLABLE double me2(int evt) const { return _me2[evt]; }
};

#endif
