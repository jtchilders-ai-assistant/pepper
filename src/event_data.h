/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2025 Carla Lopez
 * SPDX-FileCopyrightText: © 2025 Joshua Isaacson
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_HOST_EVENT_DATA_H
#define PEPPER_HOST_EVENT_DATA_H

#include "pepper/config.h"

#include "helicity.h"
#include "math.h"
#include "sm.h"
#include "vec4.h"
#include "cvec4.h"
#include "event_storage.h"
#include <type_traits>

template <typename MemSpace> 
class Event_data {

public:
  Event_data():
      n_active_helicities("n_active_helicities"),
      w(Event_view_alloc("w"),0),
      ps_w(Event_view_alloc("ps_w"),0),
      n_overweight("n_overweight"),
      max_overweight(Event_view_alloc("max_overweight")),
      _r(Event_view_alloc("r"),0),

      e(Event_view_alloc("e"),0,0),
      px(Event_view_alloc("px"),0,0),
      py(Event_view_alloc("py"),0,0),
      pz(Event_view_alloc("pz"),0,0),

      x1(Event_view_alloc("x1"),0),
      x2(Event_view_alloc("x2"),0),

      mu2(Event_view_alloc("mu2"),0),
      ps_bias(Event_view_alloc("ps_bias"),0),
      alpha_s(Event_view_alloc("alpha_s"),0),

      y(Event_view_alloc("y"),0,0),
      phi(Event_view_alloc("phi"),0,0),

      _c0(Event_view_alloc("c0"),0,0),
      _c1(Event_view_alloc("c1"),0,0),
      _c2(Event_view_alloc("c2"),0,0),
      _c3(Event_view_alloc("c3"),0,0),

      ptcl(Event_view_alloc("ptcl"),0),
      hels(Event_view_alloc("hels"),0),
      hel_conf_idx(Event_view_alloc("hel_conf_idx"),0),
      active_hel_conf_idx(Event_view_alloc("active_hel_conf_idx"),0),
      active_hels(Event_view_alloc("active_hels"),0),
      hel_selection_weights(Event_view_alloc("hel_selection_weights"),0),

      me_real(Event_view_alloc("me_real"),0,0),
      me_imag(Event_view_alloc("me_imag"),0,0),
      me2(Event_view_alloc("me2"),0),
      flav_channels(Event_view_alloc("flav_channels"),0),
      active_lc_conf_idx(Event_view_alloc("active_lc_conf_idx"),0)

  {
    event_fill(max_overweight,1.0);
  };

  // copy constructor for like-memory spaces
  template<typename T,
          typename std::enable_if<std::is_same<MemSpace,T>::value,T>::type* = nullptr>
  Event_data(const Event_data<T>& lhs):
      batch_size(lhs.batch_size),
      n_phase_space_random_numbers(lhs.n_phase_space_random_numbers),
      n_helicity_blocks(lhs.n_helicity_blocks),
      n_active_helicities(event_mirror_view(lhs.n_active_helicities)),
      n_ptcl(lhs.n_ptcl),
      n_perm(lhs.n_perm),
      n_internal_states(lhs.n_internal_states),
      n_external_states(lhs.n_external_states),
      n_external_helicity_states(lhs.n_external_helicity_states),
      n_me(lhs.n_me),
      
      w(event_mirror_view(lhs.w)),
      ps_w(event_mirror_view(lhs.ps_w)),
      n_overweight(event_mirror_view(lhs.n_overweight)),
      max_overweight(event_mirror_view(lhs.max_overweight)),
      _r(event_mirror_view(lhs._r)),

      e(event_mirror_view(lhs.e)),
      px(event_mirror_view(lhs.px)),
      py(event_mirror_view(lhs.py)),
      pz(event_mirror_view(lhs.pz)),

      x1(event_mirror_view(lhs.x1)),
      x2(event_mirror_view(lhs.x2)),

      mu2(event_mirror_view(lhs.mu2)),
      ps_bias(event_mirror_view(lhs.ps_bias)),
      alpha_s(event_mirror_view(alpha_s)),

      y(event_mirror_view(lhs.y)),
      phi(event_mirror_view(lhs.phi)),

      _c0(event_mirror_view(lhs.c0)),
      _c1(event_mirror_view(lhs.c1)),
      _c2(event_mirror_view(lhs.c2)),
      _c3(event_mirror_view(lhs.c3)),

      ptcl(event_mirror_view(lhs.ptcl)),
      hels(event_mirror_view(lhs.hels)),
      hel_conf_idx(event_mirror_view(lhs.hel_conf_idx)),
      active_hel_conf_idx(event_mirror_view(lhs.active_hel_conf_idx)),
      active_hels(event_mirror_view(lhs.active_hels)),
      hel_selection_weights(event_mirror_view(lhs.hel_selection_weights)),

      me_real(event_mirror_view(lhs.me_real)),
      me_imag(event_mirror_view(lhs.me_imag)),
      me2(event_mirror_view(lhs.me2)),
      flav_channels(event_mirror_view(lhs.flav_channels)),
      active_lc_conf_idx(event_mirror_view(lhs.active_lc_conf_idx))
      {};

  // copy constructor for unlike-memory spaces
  template<typename T,
          typename std::enable_if<!std::is_same<MemSpace,T>::value,T>::type* = nullptr>
  Event_data(const Event_data<T>& lhs):
      batch_size(lhs.batch_size),
      n_phase_space_random_numbers(lhs.n_phase_space_random_numbers),
      n_helicity_blocks(lhs.n_helicity_blocks),
      n_active_helicities(event_mirror_copy<MemSpace>(lhs.n_active_helicities)),
      n_ptcl(lhs.n_ptcl),
      n_perm(lhs.n_perm),
      n_internal_states(lhs.n_internal_states),
      n_external_states(lhs.n_external_states),
      n_external_helicity_states(lhs.n_external_helicity_states),
      n_me(lhs.n_me),
      w(event_mirror_copy<MemSpace>(lhs.w)),
      ps_w(event_mirror_copy<MemSpace>(lhs.ps_w)),
      n_overweight("n_overweight"),
      max_overweight(event_mirror_copy<MemSpace>(lhs.max_overweight)),
      _r(event_mirror_copy<MemSpace>(lhs._r)),

      e(event_mirror_copy<MemSpace>(lhs.e)),
      px(event_mirror_copy<MemSpace>(lhs.px)),
      py(event_mirror_copy<MemSpace>(lhs.py)),
      pz(event_mirror_copy<MemSpace>(lhs.pz)),

      x1(event_mirror_copy<MemSpace>(lhs.x1)),
      x2(event_mirror_copy<MemSpace>(lhs.x2)),

      xfx1(event_mirror_copy<MemSpace>(lhs.xfx1)),
      xfx2(event_mirror_copy<MemSpace>(lhs.xfx2)),

      mu2(event_mirror_copy<MemSpace>(lhs.mu2)),
      ps_bias(event_mirror_copy<MemSpace>(lhs.ps_bias)),
      alpha_s(event_mirror_copy<MemSpace>(lhs.alpha_s)),

      y(event_mirror_copy<MemSpace>(lhs.y)),
      phi(event_mirror_copy<MemSpace>(lhs.phi)),

      _c0(event_mirror_copy<MemSpace>(lhs._c0)),
      _c1(event_mirror_copy<MemSpace>(lhs._c1)),
      _c2(event_mirror_copy<MemSpace>(lhs._c2)),
      _c3(event_mirror_copy<MemSpace>(lhs._c3)),

      ptcl(event_mirror_copy<MemSpace>(lhs.ptcl)),
      hels(event_mirror_copy<MemSpace>(lhs.hels)),
      hel_conf_idx(event_mirror_copy<MemSpace>(lhs.hel_conf_idx)),
      active_hel_conf_idx(event_mirror_copy<MemSpace>(lhs.active_hel_conf_idx)),
      active_hels(event_mirror_copy<MemSpace>(lhs.active_hels)),
      hel_selection_weights(event_mirror_copy<MemSpace>(lhs.hel_selection_weights)),

      me_real(event_mirror_copy<MemSpace>(lhs.me_real)),
      me_imag(event_mirror_copy<MemSpace>(lhs.me_imag)),
      me2(event_mirror_copy<MemSpace>(lhs.me2)),
      flav_channels(event_mirror_copy<MemSpace>(lhs.flav_channels)),
      active_lc_conf_idx(event_mirror_copy<MemSpace>(lhs.active_lc_conf_idx)) {};

  int batch_size;
  int n_phase_space_random_numbers;
  int n_helicity_blocks;
  Event_view<int, MemSpace> n_active_helicities;
  int n_ptcl;
  int n_perm;
  int n_internal_states;
  int n_external_states;
  int n_external_helicity_states;
  int n_me;

  inline int auxiliary_photon_current_idx() const { return n_internal_states - 1; }

  // Weights
  Event_view<double*, MemSpace> w;
  Event_view<double*, MemSpace> ps_w;
  Event_view<int, MemSpace> n_overweight;
  Event_view<double, MemSpace> max_overweight;

  // Random numbers
  Event_view<double*, MemSpace> _r;

  // Momenta
  Event_view<double**, MemSpace> e;
  Event_view<double**, MemSpace> px;
  Event_view<double**, MemSpace> py;
  Event_view<double**, MemSpace> pz;

  // Longitudinal momentum fractions and x_i f(x_i, Q^2) products
  Event_view<double*, MemSpace> x1;
  Event_view<double*, MemSpace> x2;
  Event_view<double*, MemSpace> xfx1;
  Event_view<double*, MemSpace> xfx2;

  // Scale factors
  Event_view<double*, MemSpace> mu2;

  // Phase space biasing factors
  Event_view<double*, MemSpace> ps_bias;

  // Dynamic coupling factors
  Event_view<double*, MemSpace> alpha_s;
  // Rapidities and azimuthal angles of final-state particles
  Event_view<double**, MemSpace> y;
  Event_view<double**, MemSpace> phi;

  // Currents
  Event_view<C**, MemSpace> _c0;
  Event_view<C**, MemSpace> _c1;
  Event_view<C**, MemSpace> _c2;
  Event_view<C**, MemSpace> _c3;

  // Particle types and helicities
  Event_view<Ptcl_num*, MemSpace> ptcl;
  Event_view<Helicity*, MemSpace> hels;
  Event_view<int*, MemSpace> hel_conf_idx;
  Event_view<int*, MemSpace> active_hel_conf_idx;
  Event_view<int*, MemSpace> active_hels;
  Event_view<double*, MemSpace> hel_selection_weights;

  // Matrix elements
  Event_view<double**, MemSpace> me_real;
  Event_view<double**, MemSpace> me_imag;
  Event_view<double*, MemSpace> me2;

  // Flavour channels
  Event_view<int*, MemSpace> flav_channels;

  // Active leading colour configurations
  Event_view<int*, MemSpace> active_lc_conf_idx;

  inline double r(const int& evt, const int& i) const
  {
    return _r[i * batch_size + evt];
  }
  inline double& r(const int& evt, const int& i)
  {
    return _r[(i * batch_size) + evt];
  }
  inline void set_r(const int& evt, const int& i,
                                    const double& v) const
  {
    _r[i * batch_size + evt] = v;
  }
  inline void set_r_idx(const int& idx, const double &v) const
  {
    _r[idx] = v;
  }
  // Convenience methods to pick the appropriate random number for each purpose.
  inline double r_phase_space(int evt, int i) const
  {
    return r(evt, i);
  }
  inline double& r_phase_space(int evt, int i)
  {
    return r(evt, i);
  }
  inline double r_rambo(const int& evt, const int& p,
                                        const int& c) const
  {
    return r(evt, (p - 2) * 4 + c);
  }
  inline double r_unweighting(const int& evt) const
  {
    return r(evt, n_phase_space_random_numbers);
  }
  inline double& r_unweighting(const int& evt)
  {
    return r(evt, n_phase_space_random_numbers);
  }
  inline double r_flav_proc(const int& evt) const
  {
    return r(evt, n_phase_space_random_numbers + 1);
  }
  inline double& r_flav_proc(const int& evt)
  {
    return r(evt, n_phase_space_random_numbers + 1);
  }
  inline double r_lc_perm(const int& evt) const
  {
    return r(evt, n_phase_space_random_numbers + 2);
  }
  inline double& r_lc_perm(const int& evt)
  {
    return r(evt, n_phase_space_random_numbers + 2);
  }
  inline double r_hel(const int& block) const
  {
    return r(block, n_phase_space_random_numbers + 3);
  }
  inline double& r_hel(const int& block)
  {
    return r(block, n_phase_space_random_numbers + 3);
  }
  inline void set_r_hel(int block, double v) {
    set_r(block, n_phase_space_random_numbers + 3, v);
  }

  inline Vec4 p(const int& evt, const int& _ptcl) const
  {
    Vec4 x = {e(evt, _ptcl), px(evt, _ptcl), py(evt, _ptcl), pz(evt, _ptcl)};
    return x;
  }

  template <typename T>
  inline void set_p(int evt, int _ptcl, const T& v)
  {
    e(evt, _ptcl) = v[0];
    px(evt, _ptcl) = v[1];
    py(evt, _ptcl) = v[2];
    pz(evt, _ptcl) = v[3];
  }

  inline Vec4 internal_p(const int& evt, const int& i) const
  {
    return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
            internal_pz(evt, i)};
  }

  inline void internal_e(const int& evt, const int& i,const double& val) const
  {
    e(evt,n_external_states + i) = val;
  }
  inline double internal_e(const int& evt, const int& i) const
  {
    return e(evt,n_external_states + i);
  }

  inline void internal_px(const int& evt, const int& i,const double& val) const
  {
    px(evt,n_external_states + i) = val;
  }
  inline double internal_px(const int& evt, const int& i) const
  {
    return px(evt,n_external_states + i);
  }

  inline void internal_py(const int& evt, const int& i,const double& val) const
  {
    py(evt,n_external_states + i) = val;
  }
  inline double internal_py(const int& evt, const int& i) const
  {
    return py(evt,n_external_states + i);
  }

  inline void internal_pz(const int& evt, const int& i,const double& val) const
  {
    pz(evt,n_external_states + i) = val;
  }
  inline double internal_pz(const int& evt, const int& i) const
  {
    return pz(evt,n_external_states + i);
  }

  inline CVec4 c(const int& evt, const int& i, const Helicity helicity = Helicity::unset) const
  {
    CVec4 ret;
    ret[0] = c0(evt, i, helicity);
    ret[1] = c1(evt, i, helicity);
    ret[2] = c2(evt, i, helicity);
    ret[3] = c3(evt, i, helicity);
    return ret;
  }
  inline CVec4 internal_c(const int& evt, const int& i) const
  {
    CVec4 ret;
    ret[0] = internal_c0(evt, i);
    ret[1] = internal_c1(evt, i);
    ret[2] = internal_c2(evt, i);
    ret[3] = internal_c3(evt, i);
    return ret;
  }

  inline C c0(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return _c0(evt,i + ((int(helicity) + 1) % 2) * n_ptcl);
  }
  inline void c0(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    _c0(evt,i + ((int(helicity) + 1) % 2) * n_ptcl) = val;
  }

  inline C c1(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return _c1(evt,i + ((int(helicity) + 1) % 2) * n_ptcl);
  }
  inline void c1(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    _c1(evt,i + ((int(helicity) + 1) % 2) * n_ptcl) = val;
  }

  inline C c2(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return _c2(evt,i + ((int(helicity) + 1) % 2) * n_ptcl);
  }
  inline void c2(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    _c2(evt,i + ((int(helicity) + 1) % 2) * n_ptcl) = val;
  }

  inline C c3(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return _c3(evt,i + ((int(helicity) + 1) % 2) * n_ptcl);
  }
  inline void c3(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    _c3(evt,i + ((int(helicity) + 1) % 2) * n_ptcl) = val;
  }
  inline void set_c(const int& evt, const int& i, const CVec4& c,
             Helicity helicity = Helicity::unset) const
  {
    c0(evt, i, helicity, c[0]);
    c1(evt, i, helicity, c[1]);
    c2(evt, i, helicity, c[2]);
    c3(evt, i, helicity, c[3]);
  }
  inline void set_internal_c(const int& evt, const int& i, const CVec4& c) const
  {
    internal_c0(evt, i, c[0]);
    internal_c1(evt, i, c[1]);
    internal_c2(evt, i, c[2]);
    internal_c3(evt, i, c[3]);
  }

  inline void internal_c0(const int& evt, const int& c,const C& val) const
  {
    _c0(evt,n_external_helicity_states + c) = val;
  }
  inline C internal_c0(const int& evt, const int& c) const
  {
    return _c0(evt,n_external_helicity_states + c);
  }
  
  inline void internal_c1(const int& evt, const int& c,const C& val) const
  {
    _c1(evt,n_external_helicity_states + c) = val;
  }
  inline C internal_c1(const int& evt, const int& c) const
  {
    return _c1(evt,n_external_helicity_states + c);
  }
  
  inline void internal_c2(const int& evt, const int& c,const C& val) const
  {
    _c2(evt,n_external_helicity_states + c) = val;
  }
  inline C internal_c2(const int& evt, const int& c) const
  {
    return _c2(evt,n_external_helicity_states + c);
  }
  
  inline void internal_c3(const int& evt, const int& c,const C& val) const
  {
    _c3(evt,n_external_helicity_states + c) = val;
  }
  inline C internal_c3(const int& evt, const int& c) const
  {
    return _c3(evt,n_external_helicity_states + c);
  }

  // Precomputed base offsets (in elements) into the ptcl/hels device views
  // for a given helicity block. Lets the hot plan executor avoid repeating
  // the clamp + active_hel_conf_idx lookup on every access.
  inline int internal_base(const int& block) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    return n_internal_states * active_hel_conf_idx[local_block];
  }
  inline void internal_ptcl_at(const int base, const int& p,const Ptcl_num& val) const
  {
    ptcl[n_external_states + base + p] = val;
  }
  inline Ptcl_num internal_ptcl_at(const int base, const int& p) const
  {
    return ptcl[n_external_states + base + p];
  }
  inline void internal_helicity_at(const int base, const int& p,const Helicity& hel) const
  {
    hels[base + p] = hel;
  }
  inline Helicity internal_helicity_at(const int base, const int& p) const
  {
    return hels[base + p];
  }
  inline void internal_ptcl(const int& block, const int& p,const Ptcl_num& val) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    ptcl[n_external_states + n_internal_states * active_hel_conf_idx[local_block] + p] = val;
  }
  inline Ptcl_num internal_ptcl(const int& block, const int& p) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    return ptcl[n_external_states + n_internal_states * active_hel_conf_idx[local_block] + p];
  }
  inline Ptcl_num internal_ptcl(const int& p) const
  {
    return internal_ptcl(0, p);
  }
  
  inline Helicity helicity(const int& block, const int& p) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    return calculate_helicity(hel_conf_idx[local_block], p);
  }
  inline void internal_helicity(const int& block, const int& p,const Helicity& hel) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    hels[n_internal_states * active_hel_conf_idx[local_block] + p] = hel;
  }
  inline Helicity internal_helicity(const int& block, const int& p) const
  {
    const int local_block =
        block < n_helicity_blocks - 1 ? block : n_helicity_blocks - 1;
    return hels[n_internal_states * active_hel_conf_idx[local_block] + p];
  }
  inline double alt_me_real(const int& evt, const int& perm) const
  {
    return me_real(evt,n_perm + perm);
  }
  inline void alt_me_real(const int& evt, const int& perm,const double& val) const
  {
    me_real(evt,n_perm + perm) = val;
  }

  inline double alt_me_imag(const int& evt, const int& perm) const
  {
    return me_imag(evt,n_perm + perm);
  }
  inline void alt_me_imag(const int& evt, const int& perm,const double& val) const
  {
    me_imag(evt,n_perm + perm) = val;
  }

  inline void record_overweight(const double abs_rel_w) const
  {
    n_overweight() = n_overweight() + 1;
    const double old_max = max_overweight();
    max_overweight() = old_max > abs_rel_w ? old_max : abs_rel_w;
  }
};

// Event_data is a bundle of Kokkos::View handles plus scalars. A kernel
// argument copy is a shallow handle copy (the same semantics Kokkos uses when
// it passes functors by value), so it is safe to treat it as device copyable
// for the purposes of SYCL kernel capture checks.
#include "sycl_engine/sycl_context.h"
#if PEPPER_HAS_NATIVE_SYCL
namespace sycl {
template <typename MemSpace>
struct is_device_copyable<Event_data<MemSpace>> : std::true_type {};
} // namespace sycl
#endif

#endif
