// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef DEVICE_EVENT_DATA_CUH
#define DEVICE_EVENT_DATA_CUH

#include "config.h"

#if CUDA_FOUND

#include "cuda_utilities.h"
#include "cvec4.h"
#include "helicity.h"
#include "math.h"
#include "sm.h"
#include "vec4.h"
#include <cuda_runtime.h>

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_vector.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

class Process;
struct Helicity_settings;
struct D_device_event_data;

struct Device_event_data {
  Device_event_data(const Process&, const Helicity_settings&,
                    int batch_size, int n_phase_space_random_numbers);
  Device_event_data(const Device_event_data&);
  Device_event_data& operator=(const Device_event_data&);
  ~Device_event_data();
  void update_device_data();

  int batch_size;
  int n_phase_space_random_numbers;
  int n_helicity_blocks;
  int n_active_helicities;
  int n_ptcl;
  int n_perm;
  int n_internal_states;
  int n_external_states;
  int n_external_helicity_states;
  int n_me;

  thrust::device_vector<double> w;
  thrust::device_vector<double> r;
  thrust::device_vector<double> e, px, py, pz;
  thrust::device_vector<double> x1, x2, xfx1, xfx2;
  thrust::device_vector<double> mu2;
  thrust::device_vector<double> ps_bias;
  thrust::device_vector<double> alpha_s;
  thrust::device_vector<double> y, phi;
  thrust::device_vector<C> c0, c1, c2, c3;
  thrust::device_vector<Ptcl_num> ptcl;
  thrust::device_vector<Helicity> hels;
  thrust::device_vector<int> hel_conf_idx;
  thrust::device_vector<int> active_hel_conf_idx;
  thrust::device_vector<int> active_hels;
  thrust::device_vector<double> hel_selection_weights;
  thrust::device_vector<double> me_real, me_imag;
  thrust::device_vector<double> me2;
  thrust::device_vector<int> flav_channels;
  thrust::device_vector<int> active_lc_conf_idx;

  // convenience getters
  double* mu2_raw() { return thrust::raw_pointer_cast(&mu2[0]); }
  double* ps_bias_raw() { return thrust::raw_pointer_cast(&ps_bias[0]); }
  double* alpha_s_raw() { return thrust::raw_pointer_cast(&alpha_s[0]); }
  double* x1_raw() { return thrust::raw_pointer_cast(&x1[0]); }
  double* x2_raw() { return thrust::raw_pointer_cast(&x2[0]); }
  double* xfx1_raw() { return thrust::raw_pointer_cast(&xfx1[0]); }
  double* xfx2_raw() { return thrust::raw_pointer_cast(&xfx2[0]); }

  D_device_event_data* d;
};

struct D_device_event_data {
  int batch_size;
  int n_phase_space_random_numbers;
  int _n_helicity_blocks;
  int _n_active_helicities;
  int _n_ptcl;
  int n_perm;
  int _n_internal_states;
  int n_external_states;
  int n_external_helicity_states;
  double* _w;
  double* _r;
  double* _e;
  double* _px;
  double* _py;
  double* _pz;
  double* _x1;
  double* _x2;
  double* _xfx1;
  double* _xfx2;
  double* _mu2;
  double* _ps_bias;
  double* _alpha_s;
  double* _y;
  double* _phi;
  C* _c0;
  C* _c1;
  C* _c2;
  C* _c3;
  Ptcl_num* _ptcl;
  Helicity* _hels;
  int* _hel_conf_idx;
  int* _active_hel_conf_idx;
  int* _active_hels;
  double* _hel_selection_weights;
  double* _me_real;
  double* _me_imag;
  double* _me2;
  int* _flav_channels;
  int* _active_lc_conf_idx;

  CUDA_CALLABLE int n_helicity_blocks() const { return _n_helicity_blocks; }
  CUDA_CALLABLE int n_ptcl() const { return _n_ptcl; }
  CUDA_CALLABLE int n_active_helicities() const { return _n_active_helicities; }
  CUDA_CALLABLE int n_internal_states() const { return _n_internal_states; }
  CUDA_CALLABLE int auxiliary_photon_current_idx() const
  {
    return _n_internal_states - 1;
  }

  CUDA_CALLABLE double& w(int evt) { return _w[evt]; }
  CUDA_CALLABLE double w(int evt) const { return _w[evt]; }

  CUDA_CALLABLE void set_r(int evt, int i, double v){ _r[i * batch_size + evt] = v; }
  CUDA_CALLABLE double r(int evt, int i) const { return _r[i * batch_size + evt]; }

  // Convenience methods to pick the appropriate random number for each purpose.
  CUDA_CALLABLE double r_rambo(int evt, int p, int c) const {
    return r(evt, (p - 2) * 4 + c);
  }
  CUDA_CALLABLE double r_unweighting(int evt) const
  {
    return r(evt, n_phase_space_random_numbers);
  }
  CUDA_CALLABLE double r_flav_proc(int evt) const
  {
    return r(evt, n_phase_space_random_numbers + 1);
  }
  CUDA_CALLABLE double r_lc_perm(int evt) const
  {
    return r(evt, n_phase_space_random_numbers + 2);
  }
  CUDA_CALLABLE double r_hel(int block) const
  {
    return r(block, n_phase_space_random_numbers + 3);
  }

  CUDA_CALLABLE
  Vec4 p(int evt, int ptcl) const
  {
    return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
  }
  CUDA_CALLABLE
  Vec4 internal_p(int evt, int i) const
  {
    return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
            internal_pz(evt, i)};
  }

  CUDA_CALLABLE double& e(int evt, int ptcl) { return _e[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double e(int evt, int ptcl) const { return _e[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& px(int evt, int ptcl) { return _px[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double px(int evt, int ptcl) const { return _px[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& py(int evt, int ptcl) { return _py[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double py(int evt, int ptcl) const { return _py[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& pz(int evt, int ptcl) { return _pz[ptcl * batch_size + evt]; }
  CUDA_CALLABLE double pz(int evt, int ptcl) const { return _pz[ptcl * batch_size + evt]; }

  CUDA_CALLABLE double& internal_e(int evt, int i)
  {
    return _e[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double internal_e(int evt, int i) const
  {
    return _e[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double& internal_px(int evt, int i)
  {
    return _px[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double internal_px(int evt, int i) const
  {
    return _px[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double& internal_py(int evt, int i)
  {
    return _py[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double internal_py(int evt, int i) const
  {
    return _py[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double& internal_pz(int evt, int i)
  {
    return _pz[(n_external_states + i) * batch_size + evt];
  }
  CUDA_CALLABLE double internal_pz(int evt, int i) const
  {
    return _pz[(n_external_states + i) * batch_size + evt];
  }

  CUDA_CALLABLE
  CVec4 c(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    CVec4 ret;
    ret[0] = c0(evt, i, helicity);
    ret[1] = c1(evt, i, helicity);
    ret[2] = c2(evt, i, helicity);
    ret[3] = c3(evt, i, helicity);
    return ret;
  }
  CUDA_CALLABLE
  CVec4 internal_c(int evt, int i) const
  {
    CVec4 ret;
    ret[0] = internal_c0(evt, i);
    ret[1] = internal_c1(evt, i);
    ret[2] = internal_c2(evt, i);
    ret[3] = internal_c3(evt, i);
    return ret;
  }
  CUDA_CALLABLE
  void set_c(int evt, int i, const CVec4& c,
             Helicity helicity = Helicity::unset)
  {
    c0(evt, i, helicity) = c[0];
    c1(evt, i, helicity) = c[1];
    c2(evt, i, helicity) = c[2];
    c3(evt, i, helicity) = c[3];
  }
  CUDA_CALLABLE
  void set_internal_c(int evt, int i, const CVec4& c)
  {
    internal_c0(evt, i) = c[0];
    internal_c1(evt, i) = c[1];
    internal_c2(evt, i) = c[2];
    internal_c3(evt, i) = c[3];
  }
  CUDA_CALLABLE
  C& c0(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c0[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C c0(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c0[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C& c1(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c1[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C c1(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c1[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C& c2(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c2[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C c2(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c2[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C& c3(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c3[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }
  CUDA_CALLABLE
  C c3(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c3[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                    batch_size +
                evt];
  }

  CUDA_CALLABLE
  C& internal_c0(int evt, int c)
  {
    return _c0[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C internal_c0(int evt, int c) const
  {
    return _c0[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C& internal_c1(int evt, int c)
  {
    return _c1[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C internal_c1(int evt, int c) const
  {
    return _c1[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C& internal_c2(int evt, int c)
  {
    return _c2[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C internal_c2(int evt, int c) const
  {
    return _c2[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C& internal_c3(int evt, int c)
  {
    return _c3[(n_external_helicity_states + c) * batch_size + evt];
  }
  CUDA_CALLABLE
  C internal_c3(int evt, int c) const
  {
    return _c3[(n_external_helicity_states + c) * batch_size + evt];
  }


  CUDA_CALLABLE double& x1(int evt) { return _x1[evt]; }
  CUDA_CALLABLE double x1(int evt) const { return _x1[evt]; }

  CUDA_CALLABLE double& x2(int evt) { return _x2[evt]; }
  CUDA_CALLABLE double x2(int evt) const { return _x2[evt]; }

  CUDA_CALLABLE double& xfx1(int evt) { return _xfx1[evt]; }
  CUDA_CALLABLE double xfx1(int evt) const { return _xfx1[evt]; }

  CUDA_CALLABLE double& xfx2(int evt) { return _xfx2[evt]; }
  CUDA_CALLABLE double xfx2(int evt) const { return _xfx2[evt]; }

  CUDA_CALLABLE double& mu2(int evt) { return _mu2[evt]; }
  CUDA_CALLABLE double mu2(int evt) const { return _mu2[evt]; }

  CUDA_CALLABLE double& ps_bias(int evt) { return _ps_bias[evt]; }
  CUDA_CALLABLE double ps_bias(int evt) const { return _ps_bias[evt]; }

  CUDA_CALLABLE double& alpha_s(int evt) { return _alpha_s[evt]; }
  CUDA_CALLABLE double alpha_s(int evt) const { return _alpha_s[evt]; }

  CUDA_CALLABLE double& y(int evt, int ptcl) { return _y[(ptcl - 2) * batch_size + evt]; }
  CUDA_CALLABLE double y(int evt, int ptcl) const { return _y[(ptcl - 2) * batch_size + evt]; }

  CUDA_CALLABLE double& phi(int evt, int ptcl) { return _phi[(ptcl - 2) * batch_size + evt]; }
  CUDA_CALLABLE double phi(int evt, int ptcl) const { return _phi[(ptcl - 2) * batch_size + evt]; }

  CUDA_CALLABLE Ptcl_num& ptcl(int p) { return _ptcl[p]; }
  CUDA_CALLABLE Ptcl_num ptcl(int p) const { return _ptcl[p]; }

  CUDA_CALLABLE Ptcl_num& internal_ptcl(int block, int p)
  {
    block = std::min(block, _n_helicity_blocks - 1);
    return _ptcl[n_external_states + _n_internal_states * _active_hel_conf_idx[block] + p];
  }
  CUDA_CALLABLE Ptcl_num internal_ptcl(int block, int p) const
  {
    block = std::min(block, _n_helicity_blocks - 1);
    return _ptcl[n_external_states + _n_internal_states * _active_hel_conf_idx[block] + p];
  }

  CUDA_CALLABLE Helicity helicity(int block, int p) const
  {
    block = std::min(block, _n_helicity_blocks - 1);
    return calculate_helicity(_hel_conf_idx[block], p);
  }

  CUDA_CALLABLE Helicity& internal_helicity(int block, int p)
  {
    block = std::min(block, _n_helicity_blocks - 1);
    return _hels[_n_internal_states * _active_hel_conf_idx[block] + p];
  }
  CUDA_CALLABLE Helicity internal_helicity(int block, int p) const
  {
    block = std::min(block, _n_helicity_blocks - 1);
    return _hels[_n_internal_states * _active_hel_conf_idx[block] + p];
  }

  CUDA_CALLABLE void set_hel_conf_idx(int block, int idx)
  {
    _hel_conf_idx[block] = idx;
  }
  CUDA_CALLABLE int active_hel_conf_idx(int block)
  {
    return _active_hel_conf_idx[block];
  }
  CUDA_CALLABLE void set_active_hel_conf_idx(int block, int idx)
  {
    _active_hel_conf_idx[block] = idx;
  }

  CUDA_CALLABLE int active_hel(int idx) { return _active_hels[idx]; }

  CUDA_CALLABLE double helicity_selection_weight(int idx) const
  {
    return _hel_selection_weights[idx];
  }

  CUDA_CALLABLE int flav_channel(int evt) const
  {
    return _flav_channels[evt];
  }
  CUDA_CALLABLE void set_flav_channel(int evt, int i)
  {
    _flav_channels[evt] = i;
  }

  CUDA_CALLABLE int active_lc_conf(int evt) const
  {
    return _active_lc_conf_idx[evt];
  }
  CUDA_CALLABLE void set_active_lc_conf(int evt, int i)
  {
    _active_lc_conf_idx[evt] = i;
  }

  CUDA_CALLABLE double& me_real(int evt, int perm)
  {
    return _me_real[perm * batch_size + evt];
  }
  CUDA_CALLABLE double me_real(int evt, int perm) const
  {
    return _me_real[perm * batch_size + evt];
  }

  CUDA_CALLABLE double& me_imag(int evt, int perm)
  {
    return _me_imag[perm * batch_size + evt];
  }
  CUDA_CALLABLE double me_imag(int evt, int perm) const
  {
    return _me_imag[perm * batch_size + evt];
  }

  CUDA_CALLABLE double& alt_me_real(int evt, int perm)
  {
    return _me_real[(n_perm + perm) * batch_size + evt];
  }
  CUDA_CALLABLE double alt_me_real(int evt, int perm) const
  {
    return _me_real[(n_perm + perm) * batch_size + evt];
  }

  CUDA_CALLABLE double& alt_me_imag(int evt, int perm)
  {
    return _me_imag[(n_perm + perm) * batch_size + evt];
  }
  CUDA_CALLABLE double alt_me_imag(int evt, int perm) const
  {
    return _me_imag[(n_perm + perm) * batch_size + evt];
  }

  CUDA_CALLABLE double& me2(int evt) { return _me2[evt]; }
  CUDA_CALLABLE double me2(int evt) const { return _me2[evt]; }
};

#endif

#endif
