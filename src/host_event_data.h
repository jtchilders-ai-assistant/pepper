#ifndef PEPPER_HOST_EVENT_DATA_H
#define PEPPER_HOST_EVENT_DATA_H

#include "config.h"
#include "helicity.h"
#include "math.h"
#include "sm.h"
#include "Kokkos_Vector.hpp"
#include <vector>

struct Host_event_data {

  Host_event_data():
      w(0),
      n_overweight("n_overweight"),
      max_overweight(Kokkos::ViewAllocateWithoutInitializing("max_overweight")),
      r(0),

      e(0),
      px(0),
      py(0),
      pz(0),

      x1(0),
      x2(0)

      // y(Kokkos::ViewAllocateWithoutInitializing("y"),0),
      // phi(Kokkos::ViewAllocateWithoutInitializing("phi"),0),

      // c0(Kokkos::ViewAllocateWithoutInitializing("c0"),0),
      // c1(Kokkos::ViewAllocateWithoutInitializing("c1"),0),
      // c2(Kokkos::ViewAllocateWithoutInitializing("c2"),0),
      // c3(Kokkos::ViewAllocateWithoutInitializing("c3"),0),

      // ptcl(Kokkos::ViewAllocateWithoutInitializing("ptcl"),0),
      // hels(Kokkos::ViewAllocateWithoutInitializing("hels"),0),
      // hel_conf_idx(Kokkos::ViewAllocateWithoutInitializing("hel_conf_idx"),0),
      // active_hel_conf_idx(Kokkos::ViewAllocateWithoutInitializing("active_hel_conf_idx"),0),
      // active_hels(Kokkos::ViewAllocateWithoutInitializing("active_hels"),0),
      // hel_selection_weights(Kokkos::ViewAllocateWithoutInitializing("hel_selection_weights"),0),

      // me_real(Kokkos::ViewAllocateWithoutInitializing("me_real"),0),
      // me_imag(Kokkos::ViewAllocateWithoutInitializing("me_imag"),0),
      // me2(Kokkos::ViewAllocateWithoutInitializing("me2"),0),

      // flav_channels(Kokkos::ViewAllocateWithoutInitializing("flav_channels"),0)
      {
        Kokkos::deep_copy(max_overweight,1.0);
      };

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
  Kokkos::vector<double> w;
  // Kokkos::View<double*> w;
// #if !PEPPER_CUDA_FOUND
  Kokkos::View<int> n_overweight;
  Kokkos::View<double> max_overweight;
// #endif

  // Random numbers
  Kokkos::vector<double> r;

  // Momenta
  Kokkos::vector<double> e;
  Kokkos::vector<double> px;
  Kokkos::vector<double> py;
  Kokkos::vector<double> pz;

  // Longitudinal momentum fractions
  Kokkos::vector<double> x1;
  Kokkos::vector<double> x2;

// #if !PEPPER_CUDA_FOUND
  // Rapidities and azimuthal angles of final-state particles
  Kokkos::vector<double> y;
  Kokkos::vector<double> phi;
// #endif

  // Currents
  Kokkos::vector<C> c0;
  Kokkos::vector<C> c1;
  Kokkos::vector<C> c2;
  Kokkos::vector<C> c3;

  // Particle types and helicities
  Kokkos::vector<Ptcl_num> ptcl;
  Kokkos::vector<Helicity> hels;
  Kokkos::vector<int> hel_conf_idx;
  Kokkos::vector<int> active_hel_conf_idx;
  Kokkos::vector<int> active_hels;
  Kokkos::vector<double> hel_selection_weights;

  // Matrix elements
  Kokkos::vector<double> me_real;
  Kokkos::vector<double> me_imag;
  Kokkos::vector<double> me2;

  // Flavour channels
  Kokkos::vector<int> flav_channels;
};

#endif
