// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "device_event_data.cuh"
#include "event_data.h"
#include "helicity_configurations.h"
#include "process.h"

void Device_event_data_deleter::operator()(Device_event_data* d) { delete d; }

Device_event_data::Device_event_data(const Process& proc_group,
                                     const Helicity_settings& hel_settings,
                                     int _batch_size,
                                     int _n_phase_space_random_numbers)
{
  batch_size = _batch_size;
  n_phase_space_random_numbers = _n_phase_space_random_numbers;
  n_active_helicities = proc_group.max_n_active_helicities();
  if (hel_settings.treatment == Helicity_treatment::sampled) {
    n_helicity_blocks = (_batch_size - 1) / HELICITY_BLOCK_SIZE + 1;
  }
  else {
    n_helicity_blocks = 1;
  }
  n_ptcl = proc_group.n_ptcl();
  n_perm = proc_group.max_n_perm_qcd();

  detail::configure_internal_state_count(*this, proc_group.n_lepton_pairs());
  n_external_states = n_ptcl;

  detail::configure_helicity_state_counts(*this, hel_settings.treatment);

  detail::configure_matrix_element_counts(*this, hel_settings);

  detail::configure_storage(*this, hel_settings.treatment);
  detail::configure_particle_and_helicity_storage(*this, hel_settings.treatment);
  detail::configure_weight_and_me2_storage(*this);
  detail::configure_scale_storage(*this);
  detail::configure_coupling_storage(*this);
  detail::configure_xfx12_storage(*this);
  detail::configure_flavour_channel_storage(*this);
  detail::configure_active_lc_configuration_storage(*this);

  update_device_data();
}

Device_event_data::Device_event_data(const Device_event_data& other)
    : batch_size {other.batch_size},
      n_phase_space_random_numbers {other.n_phase_space_random_numbers},
      n_helicity_blocks {other.n_helicity_blocks},
      n_active_helicities {other.n_active_helicities},
      n_ptcl {other.n_ptcl},
      n_perm {other.n_perm},
      n_internal_states {other.n_internal_states},
      n_external_states {other.n_external_states},
      n_external_helicity_states {other.n_external_helicity_states},
      n_me {other.n_me},
      w {other.w}, r {other.r}, e {other.e}, px {other.px}, py {other.py},
      pz {other.pz},
      x1 {other.x1}, x2 {other.x2},
      xfx1 {other.xfx1}, xfx2 {other.xfx2},
      mu2 {other.mu2}, ps_bias {other.ps_bias},
      alpha_s {other.alpha_s},
      y {other.y}, phi {other.phi},
      c0 {other.c0}, c1 {other.c1}, c2 {other.c2}, c3 {other.c3},
      ptcl {other.ptcl}, hels {other.hels},
      hel_conf_idx {other.hel_conf_idx},
      active_hels {other.active_hels},
      hel_selection_weights {other.hel_selection_weights},
      active_hel_conf_idx {other.active_hel_conf_idx},
      me_real {other.me_real}, me_imag {other.me_imag}, me2 {other.me2},
      flav_channels {other.flav_channels},
      active_lc_conf_idx {other.active_lc_conf_idx}

{
  update_device_data();
}

Device_event_data& Device_event_data::operator=(const Device_event_data& other)
{
  batch_size = other.batch_size;
  n_phase_space_random_numbers = other.n_phase_space_random_numbers;
  n_helicity_blocks = other.n_helicity_blocks;
  n_active_helicities = other.n_active_helicities;
  n_ptcl = other.n_ptcl;
  n_perm = other.n_perm;
  n_internal_states = other.n_internal_states;
  n_external_states = other.n_external_states;
  n_external_helicity_states = other.n_external_helicity_states;
  n_me = other.n_me;
  w = other.w;
  r = other.r;
  e = other.e;
  px = other.px;
  py = other.py;
  pz = other.pz;
  x1 = other.x1;
  x2 = other.x2;
  xfx1 = other.xfx1;
  xfx2 = other.xfx2;
  mu2 = other.mu2;
  ps_bias = other.ps_bias;
  alpha_s = other.alpha_s;
  y = other.y;
  phi = other.phi;
  c0 = other.c0;
  c1 = other.c1;
  c2 = other.c2;
  c3 = other.c3;
  ptcl = other.ptcl;
  hels = other.hels;
  hel_conf_idx = other.hel_conf_idx;
  active_hels = other.active_hels;
  hel_selection_weights = other.hel_selection_weights;
  active_hel_conf_idx = other.active_hel_conf_idx;
  me_real = other.me_real;
  me_imag = other.me_imag;
  me2 = other.me2;
  flav_channels = other.flav_channels;
  active_lc_conf_idx = other.active_lc_conf_idx;
  update_device_data();
  return *this;
}

Device_event_data::~Device_event_data() { CUDA_CALL(cudaFree(d)); }

void Device_event_data::update_device_data()
{
  D_device_event_data data;
  data.batch_size = batch_size;
  data.n_phase_space_random_numbers = n_phase_space_random_numbers;
  data._n_helicity_blocks = n_helicity_blocks;
  data._n_active_helicities = n_active_helicities;
  data._n_ptcl = n_ptcl;
  data.n_perm = n_perm;
  data._n_internal_states = n_internal_states;
  data.n_external_states = n_external_states;
  data.n_external_helicity_states = n_external_helicity_states;
  data._w = thrust::raw_pointer_cast(&w[0]);
  data._r = thrust::raw_pointer_cast(&r[0]);
  data._e = thrust::raw_pointer_cast(&e[0]);
  data._px = thrust::raw_pointer_cast(&px[0]);
  data._py = thrust::raw_pointer_cast(&py[0]);
  data._pz = thrust::raw_pointer_cast(&pz[0]);
  data._x1 = thrust::raw_pointer_cast(&x1[0]);
  data._x2 = thrust::raw_pointer_cast(&x2[0]);
  data._xfx1 = thrust::raw_pointer_cast(&xfx1[0]);
  data._xfx2 = thrust::raw_pointer_cast(&xfx2[0]);
  data._mu2 = mu2_raw();
  data._ps_bias = ps_bias_raw();
  data._alpha_s = alpha_s_raw();
  data._y = thrust::raw_pointer_cast(&y[0]);
  data._phi = thrust::raw_pointer_cast(&phi[0]);
  data._c0 = thrust::raw_pointer_cast(&c0[0]);
  data._c1 = thrust::raw_pointer_cast(&c1[0]);
  data._c2 = thrust::raw_pointer_cast(&c2[0]);
  data._c3 = thrust::raw_pointer_cast(&c3[0]);
  data._ptcl = thrust::raw_pointer_cast(&ptcl[0]);
  data._hels = thrust::raw_pointer_cast(&hels[0]);
  data._hel_conf_idx = thrust::raw_pointer_cast(&hel_conf_idx[0]);
  data._active_hels = thrust::raw_pointer_cast(&active_hels[0]);
  data._hel_selection_weights = thrust::raw_pointer_cast(&hel_selection_weights[0]);
  data._active_hel_conf_idx = thrust::raw_pointer_cast(&active_hel_conf_idx[0]);
  data._me_real = thrust::raw_pointer_cast(&me_real[0]);
  data._me_imag = thrust::raw_pointer_cast(&me_imag[0]);
  data._me2 = thrust::raw_pointer_cast(&me2[0]);
  data._flav_channels = thrust::raw_pointer_cast(&flav_channels[0]);
  data._active_lc_conf_idx = thrust::raw_pointer_cast(&active_lc_conf_idx[0]);
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(D_device_event_data)));
  CUDA_CALL(cudaMemcpy(d, &data, sizeof(D_device_event_data),
                       cudaMemcpyHostToDevice));
}
