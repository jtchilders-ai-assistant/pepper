/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIMD_EVENT_DATA_H
#define PEPPER_SIMD_EVENT_DATA_H

#include "array_layout.h"
#include "event_handle.h"
#include "helicity.h"
#include "math.h"
#include "simd_complex.h"
#include "simd_vec4.h"
#include "sm.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_SIMD.hpp>

#include <cstddef>
#include <type_traits>

// A view of the event data that hands out W consecutive events at a time.
//
// The recursion kernels are templated on the event-data type and index one
// event at a time. This adapter keeps the same accessor names and call shapes,
// and covers W (lane width) events from g to g+W-1. Here g is the event index
// of the first lane and a multiple of W. The adapter returns vector types
// instead of scalars. A kernel written generically against the scalar
// Event_data therefore processes W events per invocation when using this
// adapter.
//
// Requires the split current storage of PEPPER_SIMD_ENABLED builds (see
// current_component.h).

namespace Pepper_simd {

// A vector load of W consecutive doubles at &view(g, col) covers W events
// only if the event index is stride-1 (LayoutLeft). Under LayoutRight it would
// silently read W particles of a single event.
static_assert(W == 1 || std::is_same_v<Pepper_array_layout, Kokkos::LayoutLeft>,
              "cross-event SIMD loads assume the event index is stride-1");

// Helicity block membership is `i / HELICITY_BLOCK_SIZE`, and the kernels treat
// it as lane-uniform. This requires the helicity block size to be a multiple
// of the SIMD width.
static_assert(HELICITY_BLOCK_SIZE % W == 0);

template <typename Event_data_t> class Simd_event_data {
public:
  using Real = Simd;
  using Cplx = Basic_complex<Simd>;
  using Vec = Basic_vec4<Simd>;
  using CVec = Basic_cvec4<Simd>;

  static_assert(decltype(Event_data_t::_c0)::is_split,
                "Simd_event_data requires the split current storage of "
                "PEPPER_SIMD_ENABLED builds");

  KOKKOS_FORCEINLINE_FUNCTION explicit Simd_event_data(const Event_data_t& data)
      : d {data},
        batch_size {data.batch_size},
        n_helicity_blocks {data.n_helicity_blocks},
        n_ptcl {data.n_ptcl},
        n_perm {data.n_perm},
        n_internal_states {data.n_internal_states},
        n_external_states {data.n_external_states},
        n_external_helicity_states {data.n_external_helicity_states},
        n_me {data.n_me}
  {
  }

  // The wrapped scalar event data. It holds only Kokkos::View handles, so
  // copying it is cheap.
  Event_data_t d;

  // Lane-uniform counts, mirrored as data members so that kernel code can go on
  // writing `evt.n_ptcl` unchanged.
  int batch_size;
  int n_helicity_blocks;
  int n_ptcl;
  int n_perm;
  int n_internal_states;
  int n_external_states;
  int n_external_helicity_states;
  int n_me;

  // ------------------------------------------------------------ raw accessors

  KOKKOS_FORCEINLINE_FUNCTION Simd w(int g) const { return load(d.w, g); }

  // Check if the events of all W lanes are cut away (w == 0). If so, the
  // recursion can skip the group.
  KOKKOS_FORCEINLINE_FUNCTION bool none_live(int g) const
  {
    return Kokkos::Experimental::none_of(w(g) != 0.0);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd e(int g, int p) const
  {
    return load(d.e, g, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION Simd px(int g, int p) const
  {
    return load(d.px, g, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION Simd py(int g, int p) const
  {
    return load(d.py, g, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION Simd pz(int g, int p) const
  {
    return load(d.pz, g, p);
  }

  KOKKOS_FORCEINLINE_FUNCTION Vec p(int g, int _ptcl) const
  {
    return {{e(g, _ptcl), px(g, _ptcl), py(g, _ptcl), pz(g, _ptcl)}};
  }

  // -------------------------------------------------------- internal momenta

  KOKKOS_FORCEINLINE_FUNCTION Simd internal_e(int g, int i) const
  {
    return load(d.e, g, n_external_states + i);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_e(int g, int i, const Simd& v) const
  {
    store(d.e, g, n_external_states + i, v);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd internal_px(int g, int i) const
  {
    return load(d.px, g, n_external_states + i);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_px(int g, int i,
                                               const Simd& v) const
  {
    store(d.px, g, n_external_states + i, v);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd internal_py(int g, int i) const
  {
    return load(d.py, g, n_external_states + i);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_py(int g, int i,
                                               const Simd& v) const
  {
    store(d.py, g, n_external_states + i, v);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd internal_pz(int g, int i) const
  {
    return load(d.pz, g, n_external_states + i);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_pz(int g, int i,
                                               const Simd& v) const
  {
    store(d.pz, g, n_external_states + i, v);
  }

  KOKKOS_FORCEINLINE_FUNCTION Vec internal_p(int g, int i) const
  {
    return {{internal_e(g, i), internal_px(g, i), internal_py(g, i),
             internal_pz(g, i)}};
  }

  // --------------------------------------------------------- external currents

  // Same column arithmetic as Event_data::c0 and friends.
  KOKKOS_FORCEINLINE_FUNCTION int helicity_column(int i,
                                                  Helicity helicity) const
  {
    return i + ((int(helicity) + 1) % 2) * n_ptcl;
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx c0(int g, int i,
                                      Helicity helicity = Helicity::unset) const
  {
    const int col {helicity_column(i, helicity)};
    return {load(d._c0.re(), g, col), load(d._c0.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void c0(int g, int i, Helicity helicity,
                                      const Cplx& v) const
  {
    const int col {helicity_column(i, helicity)};
    store(d._c0.re(), g, col, v.re);
    store(d._c0.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx c1(int g, int i,
                                      Helicity helicity = Helicity::unset) const
  {
    const int col {helicity_column(i, helicity)};
    return {load(d._c1.re(), g, col), load(d._c1.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void c1(int g, int i, Helicity helicity,
                                      const Cplx& v) const
  {
    const int col {helicity_column(i, helicity)};
    store(d._c1.re(), g, col, v.re);
    store(d._c1.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx c2(int g, int i,
                                      Helicity helicity = Helicity::unset) const
  {
    const int col {helicity_column(i, helicity)};
    return {load(d._c2.re(), g, col), load(d._c2.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void c2(int g, int i, Helicity helicity,
                                      const Cplx& v) const
  {
    const int col {helicity_column(i, helicity)};
    store(d._c2.re(), g, col, v.re);
    store(d._c2.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx c3(int g, int i,
                                      Helicity helicity = Helicity::unset) const
  {
    const int col {helicity_column(i, helicity)};
    return {load(d._c3.re(), g, col), load(d._c3.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void c3(int g, int i, Helicity helicity,
                                      const Cplx& v) const
  {
    const int col {helicity_column(i, helicity)};
    store(d._c3.re(), g, col, v.re);
    store(d._c3.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION CVec c(int g, int i,
                                     Helicity helicity = Helicity::unset) const
  {
    return {{c0(g, i, helicity), c1(g, i, helicity), c2(g, i, helicity),
             c3(g, i, helicity)}};
  }

  KOKKOS_FORCEINLINE_FUNCTION void
  set_c(int g, int i, const CVec& v, Helicity helicity = Helicity::unset) const
  {
    c0(g, i, helicity, v[0]);
    c1(g, i, helicity, v[1]);
    c2(g, i, helicity, v[2]);
    c3(g, i, helicity, v[3]);
  }

  // --------------------------------------------------------- internal currents

  KOKKOS_FORCEINLINE_FUNCTION Cplx internal_c0(int g, int c_idx) const
  {
    const int col {n_external_helicity_states + c_idx};
    return {load(d._c0.re(), g, col), load(d._c0.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_c0(int g, int c_idx,
                                               const Cplx& v) const
  {
    const int col {n_external_helicity_states + c_idx};
    store(d._c0.re(), g, col, v.re);
    store(d._c0.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx internal_c1(int g, int c_idx) const
  {
    const int col {n_external_helicity_states + c_idx};
    return {load(d._c1.re(), g, col), load(d._c1.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_c1(int g, int c_idx,
                                               const Cplx& v) const
  {
    const int col {n_external_helicity_states + c_idx};
    store(d._c1.re(), g, col, v.re);
    store(d._c1.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx internal_c2(int g, int c_idx) const
  {
    const int col {n_external_helicity_states + c_idx};
    return {load(d._c2.re(), g, col), load(d._c2.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_c2(int g, int c_idx,
                                               const Cplx& v) const
  {
    const int col {n_external_helicity_states + c_idx};
    store(d._c2.re(), g, col, v.re);
    store(d._c2.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION Cplx internal_c3(int g, int c_idx) const
  {
    const int col {n_external_helicity_states + c_idx};
    return {load(d._c3.re(), g, col), load(d._c3.im(), g, col)};
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_c3(int g, int c_idx,
                                               const Cplx& v) const
  {
    const int col {n_external_helicity_states + c_idx};
    store(d._c3.re(), g, col, v.re);
    store(d._c3.im(), g, col, v.im);
  }

  KOKKOS_FORCEINLINE_FUNCTION CVec internal_c(int g, int i) const
  {
    return {{internal_c0(g, i), internal_c1(g, i), internal_c2(g, i),
             internal_c3(g, i)}};
  }

  KOKKOS_FORCEINLINE_FUNCTION void set_internal_c(int g, int i,
                                                  const CVec& v) const
  {
    internal_c0(g, i, v[0]);
    internal_c1(g, i, v[1]);
    internal_c2(g, i, v[2]);
    internal_c3(g, i, v[3]);
  }

  // --------------------------------------------------------- matrix elements

  KOKKOS_FORCEINLINE_FUNCTION Simd me_real(int g, int perm) const
  {
    return load(d.me_real, g, perm);
  }
  KOKKOS_FORCEINLINE_FUNCTION Simd me_imag(int g, int perm) const
  {
    return load(d.me_imag, g, perm);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd me2(int g) const { return load(d.me2, g); }
  // Masked like add_me.
  KOKKOS_FORCEINLINE_FUNCTION void set_me2(int g, const Simd& v) const
  {
    const Simd old {load(d.me2, g)};
    store(d.me2, g, Kokkos::Experimental::condition(w(g) != 0.0, v, old));
  }

  // Adds delta to the matrix element of the live lanes (w != 0) only.
  // Mask cut-away lanes to keep their ME values unchanged.
  KOKKOS_FORCEINLINE_FUNCTION void add_me(int g, int perm,
                                          const Cplx& delta) const
  {
    const auto live {w(g) != 0.0};
    const Simd old_re {load(d.me_real, g, perm)};
    const Simd old_im {load(d.me_imag, g, perm)};
    store(d.me_real, g, perm,
          Kokkos::Experimental::condition(live, old_re + delta.re, old_re));
    store(d.me_imag, g, perm,
          Kokkos::Experimental::condition(live, old_im + delta.im, old_im));
  }
  KOKKOS_FORCEINLINE_FUNCTION void add_alt_me(int g, int perm,
                                              const Cplx& delta) const
  {
    add_me(g, n_perm + perm, delta);
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd alt_me_real(int g, int perm) const
  {
    return load(d.me_real, g, n_perm + perm);
  }
  // Masked like add_me. Callers use these setters as read-modify-write, and
  // only the setter still knows the old value to keep on dead lanes.
  KOKKOS_FORCEINLINE_FUNCTION void alt_me_real(int g, int perm,
                                               const Simd& v) const
  {
    const Simd old {load(d.me_real, g, n_perm + perm)};
    store(d.me_real, g, n_perm + perm,
          Kokkos::Experimental::condition(w(g) != 0.0, v, old));
  }

  KOKKOS_FORCEINLINE_FUNCTION Simd alt_me_imag(int g, int perm) const
  {
    return load(d.me_imag, g, n_perm + perm);
  }
  KOKKOS_FORCEINLINE_FUNCTION void alt_me_imag(int g, int perm,
                                               const Simd& v) const
  {
    const Simd old {load(d.me_imag, g, n_perm + perm)};
    store(d.me_imag, g, n_perm + perm,
          Kokkos::Experimental::condition(w(g) != 0.0, v, old));
  }

  // ------------------------------------------------- lane-uniform passthrough
  //
  // These depend only on loop indices and the helicity block, never on the
  // event index, so they are the same for every lane.

  KOKKOS_FORCEINLINE_FUNCTION Ptcl_num ptcl(int i) const { return d.ptcl(i); }

  KOKKOS_FORCEINLINE_FUNCTION int n_real_currents() const
  {
    return d.n_real_currents();
  }
  KOKKOS_FORCEINLINE_FUNCTION int
  auxiliary_photon_current_idx(int current) const
  {
    return d.auxiliary_photon_current_idx(current);
  }

  KOKKOS_FORCEINLINE_FUNCTION Ptcl_num internal_ptcl(int block, int p) const
  {
    return d.internal_ptcl(block, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_ptcl(int block, int p,
                                                 const Ptcl_num& v) const
  {
    d.internal_ptcl(block, p, v);
  }

  KOKKOS_FORCEINLINE_FUNCTION Helicity helicity(int block, int p) const
  {
    return d.helicity(block, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION Helicity internal_helicity(int block, int p) const
  {
    return d.internal_helicity(block, p);
  }
  KOKKOS_FORCEINLINE_FUNCTION void internal_helicity(int block, int p,
                                                     const Helicity& h) const
  {
    d.internal_helicity(block, p, h);
  }

private:
  // Loads and stores of W consecutive events, starting at event index g.
  // For W == 1, the view is indexed directly.

  template <typename V>
  KOKKOS_FORCEINLINE_FUNCTION static Simd load(const V& v, int g)
  {
    if constexpr (W == 1) {
      return v(g);
    }
    else {
      return load_unaligned<Simd>(&v(g));
    }
  }

  template <typename V>
  KOKKOS_FORCEINLINE_FUNCTION static Simd load(const V& v, int g, int col)
  {
    if constexpr (W == 1) {
      return v(g, col);
    }
    else {
      return load_unaligned<Simd>(&v(g, col));
    }
  }

  template <typename V>
  KOKKOS_FORCEINLINE_FUNCTION static void store(const V& v, int g,
                                                const Simd& x)
  {
    if constexpr (W == 1) {
      v(g) = x[0];
    }
    else {
      store_unaligned(x, &v(g));
    }
  }

  template <typename V>
  KOKKOS_FORCEINLINE_FUNCTION static void store(const V& v, int g, int col,
                                                const Simd& x)
  {
    if constexpr (W == 1) {
      v(g, col) = x[0];
    }
    else {
      store_unaligned(x, &v(g, col));
    }
  }
};

// Number of W-wide groups needed to cover `batch_size` events. The last group
// may extend beyond the batch into the padded rows of the event tables, where
// the weights are zero.
KOKKOS_FORCEINLINE_FUNCTION constexpr int n_groups(int batch_size)
{
  return (batch_size + int(W) - 1) / int(W);
}

} // namespace Pepper_simd

#endif
