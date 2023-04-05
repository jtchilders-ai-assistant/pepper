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
      w(Kokkos::ViewAllocateWithoutInitializing("w"),0),
      n_overweight("n_overweight"),
      max_overweight(Kokkos::ViewAllocateWithoutInitializing("max_overweight")),
      r(Kokkos::ViewAllocateWithoutInitializing("r"),0),

      e(Kokkos::ViewAllocateWithoutInitializing("e"),0),
      px(Kokkos::ViewAllocateWithoutInitializing("px"),0),
      py(Kokkos::ViewAllocateWithoutInitializing("py"),0),
      pz(Kokkos::ViewAllocateWithoutInitializing("pz"),0),

      x1(Kokkos::ViewAllocateWithoutInitializing("x1"),0),
      x2(Kokkos::ViewAllocateWithoutInitializing("x2"),0),

      y(Kokkos::ViewAllocateWithoutInitializing("y"),0),
      phi(Kokkos::ViewAllocateWithoutInitializing("phi"),0),

      c0(Kokkos::ViewAllocateWithoutInitializing("c0"),0),
      c1(Kokkos::ViewAllocateWithoutInitializing("c1"),0),
      c2(Kokkos::ViewAllocateWithoutInitializing("c2"),0),
      c3(Kokkos::ViewAllocateWithoutInitializing("c3"),0),

      ptcl(Kokkos::ViewAllocateWithoutInitializing("ptcl"),0),
      hels(Kokkos::ViewAllocateWithoutInitializing("hels"),0),
      hel_conf_idx(Kokkos::ViewAllocateWithoutInitializing("hel_conf_idx"),0),
      active_hel_conf_idx(Kokkos::ViewAllocateWithoutInitializing("active_hel_conf_idx"),0),
      active_hels(Kokkos::ViewAllocateWithoutInitializing("active_hels"),0),
      hel_selection_weights(Kokkos::ViewAllocateWithoutInitializing("hel_selection_weights"),0),

      me_real(Kokkos::ViewAllocateWithoutInitializing("me_real"),0),
      me_imag(Kokkos::ViewAllocateWithoutInitializing("me_imag"),0),
      me2(Kokkos::ViewAllocateWithoutInitializing("me2"),0)

      // flav_channels(Kokkos::ViewAllocateWithoutInitializing("flav_channels"),0)
      {
        Kokkos::deep_copy(max_overweight,1.0);
        
      };
      // KOKKOS_INLINE_FUNCTION Host_event_data(const Host_event_data& h):
      // w(h.w),
      // n_overweight(h.n_overweight),
      // max_overweight(h.max_overweight),
      // r(h.r),

      // e(h.e),
      // px(h.px),
      // py(h.py),
      // pz(h.pz),

      // x1(h.x1),
      // x2(h.x2),

      // y(h.y),
      // phi(h.phi),

      // c0(h.c0),
      // c1(h.c1),
      // c2(h.c2),
      // c3(h.c3),

      // ptcl(h.ptcl),
      // hels(h.hels),
      // hel_conf_idx(h.hel_conf_idx),
      // active_hel_conf_idx(h.active_hel_conf_idx),
      // active_hels(h.active_hels),
      // hel_selection_weights(h.hel_selection_weights),

      // me_real(h.me_real),
      // me_imag(h.me_imag),
      // me2(h.me2)
      // {
      //   batch_size = h.batch_size;
      //   n_phase_space_random_numbers = h.n_phase_space_random_numbers;
      //   n_helicity_blocks = h.n_helicity_blocks;
      //   n_active_helicities = h.n_active_helicities;
      //   n_ptcl = h.n_ptcl;
      //   n_perm = h.n_perm;
      //   n_internal_states = h.n_internal_states;
      //   n_external_states = h.n_external_states;
      //   n_external_helicity_states = h.n_external_helicity_states;
      //   n_me = h.n_me;

      // };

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
  Kokkos::View<double*> w;
// #if !PEPPER_CUDA_FOUND
  Kokkos::View<int> n_overweight;
  Kokkos::View<double> max_overweight;
// #endif

  // Random numbers
  Kokkos::View<double*> r;

  // Momenta
  Kokkos::View<double*> e;
  Kokkos::View<double*> px;
  Kokkos::View<double*> py;
  Kokkos::View<double*> pz;

  // Longitudinal momentum fractions
  Kokkos::View<double*> x1;
  Kokkos::View<double*> x2;
  // Kokkos::vector<double> x1;
  // Kokkos::vector<double> x2;

// #if !PEPPER_CUDA_FOUND
  // Rapidities and azimuthal angles of final-state particles
  Kokkos::View<double*> y;
  Kokkos::View<double*> phi;
  // Kokkos::vector<double> y;
  // Kokkos::vector<double> phi;
// #endif

  // Currents
  Kokkos::View<C*> c0;
  Kokkos::View<C*> c1;
  Kokkos::View<C*> c2;
  Kokkos::View<C*> c3;
  // Kokkos::vector<C> c0;
  // Kokkos::vector<C> c1;
  // Kokkos::vector<C> c2;
  // Kokkos::vector<C> c3;

  // Particle types and helicities
  // Kokkos::vector<Ptcl_num> ptcl;
  // Kokkos::vector<Helicity> hels;
  // Kokkos::vector<int> hel_conf_idx;
  // Kokkos::vector<int> active_hel_conf_idx;
  // Kokkos::vector<int> active_hels;
  // Kokkos::vector<double> hel_selection_weights;
  Kokkos::View<Ptcl_num*> ptcl;
  Kokkos::View<Helicity*> hels;
  Kokkos::View<int*> hel_conf_idx;
  Kokkos::View<int*> active_hel_conf_idx;
  Kokkos::View<int*> active_hels;
  Kokkos::View<double*> hel_selection_weights;
  

  // Matrix elements
  // Kokkos::vector<double> me_real;
  // Kokkos::vector<double> me_imag;
  Kokkos::View<double*> me_real;
  Kokkos::View<double*> me_imag;
  // Kokkos::vector<double> me2;
  Kokkos::View<double*> me2;

  // Flavour channels
  std::vector<int> flav_channels;
  // Kokkos::View<int*> flav_channels;
};

#endif
