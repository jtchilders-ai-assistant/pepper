// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_HOST_EVENT_DATA_H
#define PEPPER_HOST_EVENT_DATA_H

#include "config.h"
#include "helicity.h"
#include "math.h"
#include "sm.h"
#include <vector>

struct Host_event_data {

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

  // Weights
  std::vector<double> w;
#if !CUDA_FOUND
  int n_overweight {0};
  double max_overweight {1.0};
#endif

  // Random numbers
  std::vector<double> r;

  // Momenta
  std::vector<double> e;
  std::vector<double> px;
  std::vector<double> py;
  std::vector<double> pz;

  // Longitudinal momentum fractions and x_i f(x_i, Q^2) products
  std::vector<double> x1;
  std::vector<double> x2;
  std::vector<double> xfx1;
  std::vector<double> xfx2;

  // Scale factors
  std::vector<double> mu2;

  // Dynamic coupling factors
  std::vector<double> alpha_s;

  // phase space biasing factor
  std::vector<double> ps_bias;

#if !CUDA_FOUND
  // Rapidities and azimuthal angles of final-state particles
  std::vector<double> y;
  std::vector<double> phi;
#endif

  // Currents
  std::vector<C> c0;
  std::vector<C> c1;
  std::vector<C> c2;
  std::vector<C> c3;

  // Particle types and helicities
  std::vector<Ptcl_num> ptcl;
  std::vector<Helicity> hels;
  std::vector<int> hel_conf_idx;
  std::vector<int> active_hel_conf_idx;
  std::vector<int> active_hels;
  std::vector<double> hel_selection_weights;

  // Matrix elements
  std::vector<double> me_real;
  std::vector<double> me_imag;
  std::vector<double> me2;

  // Flavour channels
  std::vector<int> flav_channels;

  // Active leading colour configurations
  std::vector<int> active_lc_conf_idx;
};

#endif
