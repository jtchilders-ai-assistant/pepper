/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_RECURSION_KERNEL_H
#define PEPPER_RECURSION_KERNEL_H

#include "event_handle.h"
#include "helicity.h"
#include "kernel_macros.h"
#include "math.h"
#include "permutations.h"
#include "recursion.h"
#include "sm.h"

// Do not inline large kernels into the dispatch loop on the CPU. There they
// make the loop spill registers for every vertex type, so such a kernel is
// better kept as a separate function.
#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#define PEPPER_HOST_NOINLINE __attribute__((noinline))
#else
#define PEPPER_HOST_NOINLINE
#endif

template <typename Permutations_t, typename event_data>
KOKKOS_INLINE_FUNCTION void
prepare_momenta_kernel(const event_data& evt, int i, int perm_idx,
                       const Permutations_t& perm, const int& perm_size)
{
  if (evt.none_live(i))
    return;

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only. Then calculate all partial sums.
  for (int to {0}; to < evt.n_ptcl - 1; ++to) {
    const int from {perm(perm_idx * perm_size + (to + 1))};
    evt.internal_e(i, to, evt.e(i, from));
    evt.internal_px(i, to, evt.px(i, from));
    evt.internal_py(i, to, evt.py(i, from));
    evt.internal_pz(i, to, evt.pz(i, from));
  }

  // Calculate internal momenta sums.
  for (int diag {0}, from2 {1}, to {evt.n_ptcl - 1}; diag < evt.n_ptcl - 2; ++diag) {
    // diag gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < evt.n_ptcl - 2 - diag; from1++, from2++, to++) {
      evt.internal_e(i, to, evt.internal_e(i, from1) + evt.internal_e(i, from2));
      evt.internal_px(i, to, evt.internal_px(i, from1) + evt.internal_px(i, from2));
      evt.internal_py(i, to, evt.internal_py(i, from1) + evt.internal_py(i, from2));
      evt.internal_pz(i, to, evt.internal_pz(i, from1) + evt.internal_pz(i, from2));
    }
    from2++;
  }
}

template<typename Permutations_t, typename event_data>
KOKKOS_INLINE_FUNCTION void
prepare_currents_kernel(const event_data& evt, const int& i,const int& perm_idx,
                        const bool& should_resolve_helicity,
                        const Permutations_t& perm,
                        const int& perm_size,
                        const sm_properties& smprops)
{
  if (evt.none_live(i))
    return;

  // Copy external helicity states into internal current storage re-ordered
  // according to the permutation, leaving out the state of the particle which
  // takes part in the final contraction only. This is very similar to copying
  // the external momenta. The only difference is that in case of helicity
  // summing, we must copy the correct state according to the current helicity
  // configuration. Also copy the particle type.
  const int block {i / HELICITY_BLOCK_SIZE};
  for (int to {0}; to < evt.n_ptcl - 1; ++to) {
    const int from {perm(perm_idx * perm_size + (to + 1))};
    const Helicity hel {evt.helicity(block, from)};
    evt.internal_helicity(block, to, hel);
    Helicity h_for_access {hel};
    if (!should_resolve_helicity) {
      // To access currents with sampled helicities, we need to use unset.
      h_for_access = Helicity::unset;
    }
    const Ptcl_num ptcl {evt.ptcl(from)};
    evt.internal_ptcl(block, to, ptcl);
    if (ptcl == GLUON) {
      evt.set_internal_c(i, to, evt.c(i, from, h_for_access));
    }
    else {
      // For efficiency reasons, massless non-zero spinor components are
      // always stored in the first two components (then we do never need to
      // access the other components).
      evt.internal_c0(i, to, evt.c0(i, from, h_for_access));
      evt.internal_c1(i, to, evt.c1(i, from, h_for_access));
      if (smprops.mass(ptcl) == 0.0) {
        evt.internal_c2(i, to, 0.0);
        evt.internal_c3(i, to, 0.0);
      }
      else {
        evt.internal_c2(i, to, evt.c2(i, from, h_for_access));
        evt.internal_c3(i, to, evt.c3(i, from, h_for_access));
      }
    }
  }
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void
reset_internal_currents_kernel(const event_data& evt, const int& i)
{
  if (evt.none_live(i))
    return;

  for (int to {evt.n_ptcl - 1}; to < evt.n_internal_states; ++to) {
    evt.internal_c0(i, to, 0.0);
    evt.internal_c1(i, to, 0.0);
    evt.internal_c2(i, to, 0.0);
    evt.internal_c3(i, to, 0.0);
  }
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void
reset_internal_particles_kernel(const event_data& evt, const int& b)
{
  constexpr auto _NO_PTCL = NO_PTCL;
  for (int to {evt.n_ptcl - 1}; to < evt.n_ptcl * (evt.n_ptcl - 1) / 2; ++to) {
    evt.internal_ptcl(b, to, _NO_PTCL);
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void reset_internal_currents_kernel(const event_data& evt, int i,
                                           int min_row, int min_column)
{
  if (evt.none_live(i))
    return;
  
  // Iterate diagonals of the current matrix.
  for (int m {1}; m < evt.n_ptcl; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < evt.n_ptcl - m - 1; k++) {
      if (is_readonly(m, k, evt.n_ptcl, min_row, min_column))
        continue;
      const int current {index(k, k + m, evt.n_ptcl)};
      evt.internal_c0(i, current, 0.0);
      evt.internal_c1(i, current, 0.0);
      evt.internal_c2(i, current, 0.0);
      evt.internal_c3(i, current, 0.0);
    }
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void reset_internal_particles_kernel(const event_data& evt, const int& b,
                                            int min_row, int min_column)
{
  constexpr auto _NO_PTCL = NO_PTCL;
  for (int m {1}; m < evt.n_ptcl; m++) {
    for (int k {0}; k < evt.n_ptcl - m - 1; k++) {
      if (is_readonly(m, k, evt.n_ptcl, min_row, min_column))
        continue;
      const int current {index(k, k + m, evt.n_ptcl)};
      evt.internal_ptcl(b, current, _NO_PTCL);
    }
  }
}

template<typename event_data>
PEPPER_HOST_NOINLINE KOKKOS_INLINE_FUNCTION void evaluate_ggg_vertex_kernel(const event_data& evt, int i, int i1,
                                       int i2, int i3)
{
  using Cplx = typename event_data::Cplx;
  using Vec = typename event_data::Vec;
  using CVec = typename event_data::CVec;
  CVec ja {evt.internal_c(i, i1)};
  CVec jb {evt.internal_c(i, i2)};
  Vec pa {evt.internal_p(i, i1)};
  Vec pb {evt.internal_p(i, i2)};

  constexpr auto _GLUON = GLUON;
  Vec pab {pa + pb};
  // For the minus sign from outgoing momenta, see (A.1a) in arXiv:1507.00332v3.
  // Subtracts jc = x jb + y (pa - pb) - z ja from the outgoing current.
  const Cplx x {ja * (pb + pab)};
  const Cplx y {ja * jb};
  const Cplx z {jb * (pa + pab)};
  const Vec d {pa - pb};
  CVec c {evt.internal_c(i, i3)};
  for (int k {0}; k < 4; ++k)
    c[k] = fmadd(z, ja[k], fmadd(-y, d[k], fmadd(-x, jb[k], c[k])));
  evt.set_internal_c(i, i3, c);

  const int block {i / HELICITY_BLOCK_SIZE};
  evt.internal_helicity(block, i3, Helicity::unset);
  evt.internal_ptcl(block, i3, _GLUON);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void
evaluate_fvf_vertex_kernel(const event_data& evt, int i, int i1, int i2, int i3,
                           Ptcl_num p, C coupling, Ptcl_num p_out)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h {evt.internal_helicity(block, i1)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;

  // Obtain fermion spinor `s` and vector-boson 4-vector `j`
  const Cplx s0 {evt.internal_c0(i, i1)};
  const Cplx s1 {evt.internal_c1(i, i1)};
  CVec j {evt.internal_c(i, i2)};

  // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
  const Cplx j_plus {j.p_plus()};
  const Cplx j_minus {j.p_minus()};
  const Cplx j_perp {j[1] + C(0,1) * j[2]};
  const Cplx j_perp_star {j[1] - C(0,1) * j[2]};
  Cplx upper, lower;
  if (p > 0) {
    // ubar-j vertex
    if (h == Helicity::plus) {
      upper = fmadd(s0, j_minus, -(s1 * j_perp));
      lower = fmadd(-s0, j_perp_star, s1 * j_plus);
    }
    else {
      upper = fmadd(s0, j_plus, s1 * j_perp);
      lower = fmadd(s0, j_perp_star, s1 * j_minus);
    }
  }
  else {
    // j-v vertex
    if (h == Helicity::plus) {
      upper = fmadd(s0, j_plus, s1 * j_perp_star);
      lower = fmadd(s0, j_perp, s1 * j_minus);
    }
    else {
      upper = fmadd(s0, j_minus, -(s1 * j_perp_star));
      lower = fmadd(-s0, j_perp, s1 * j_plus);
    }
  }

  evt.internal_c0(i, i3, fmadd(upper, coupling, evt.internal_c0(i, i3)));
  evt.internal_c1(i, i3, fmadd(lower, coupling, evt.internal_c1(i, i3)));

  evt.internal_helicity(block, i3, h);
  evt.internal_ptcl(block, i3, p_out);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void
evaluate_fvf_vertex_kernel(const event_data& evt, int i, int i1, int i2, int i3,
                           Ptcl_num p, C coupling)
{
   evaluate_fvf_vertex_kernel(evt, i, i1, i2, i3, p, coupling, p);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_qgq_vertex_kernel(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                Ptcl_num p, C coupling)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h {evt.internal_helicity(block, i1)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;

  // Obtain quark spinor s and gluon 4-vector j
  const Cplx s0 {evt.internal_c0(i, i1)};
  const Cplx s1 {evt.internal_c1(i, i1)};
  CVec j {evt.internal_c(i, i2)};

  // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
  const Cplx j_plus {j.p_plus()};
  const Cplx j_minus {j.p_minus()};
  const Cplx j_perp {j[1] + C(0,1) * j[2]};
  const Cplx j_perp_star {j[1] - C(0,1) * j[2]};
  Cplx upper, lower;
  if (p > 0) {
    // ubar-j vertex
    if (h == Helicity::plus) {
      upper = fmadd(s0, j_minus, -(s1 * j_perp));
      lower = fmadd(-s0, j_perp_star, s1 * j_plus);
    }
    else {
      upper = fmadd(s0, j_plus, s1 * j_perp);
      lower = fmadd(s0, j_perp_star, s1 * j_minus);
    }
  }
  else {
    // j-v vertex
    if (h == Helicity::plus) {
      upper = fmadd(s0, j_plus, s1 * j_perp_star);
      lower = fmadd(s0, j_perp, s1 * j_minus);
    }
    else {
      upper = fmadd(s0, j_minus, -(s1 * j_perp_star));
      lower = fmadd(-s0, j_perp, s1 * j_plus);
    }
  }
  evt.internal_c0(i, i3, fmadd(upper, coupling, evt.internal_c0(i, i3)));
  evt.internal_c1(i, i3, fmadd(lower, coupling, evt.internal_c1(i, i3)));
  evt.internal_helicity( block, i3, evt.internal_helicity(block, i1));
  evt.internal_ptcl( block, i3, p);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_fvf_vertex_kernel(
    const event_data& evt, int i, int i1, int i2, int i3, Ptcl_num p,
    C coupling_plus, C coupling_minus, Ptcl_num p_out)
{
  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  CVec s {evt.internal_c(i, i1)};
  CVec j {evt.internal_c(i, i2)};

  // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
  const Cplx j_plus {j.p_plus()};
  const Cplx j_minus {j.p_minus()};
  const Cplx j_perp {j[1] + C(0,1) * j[2]};
  const Cplx j_perp_star {j[1] - C(0,1) * j[2]};
  CVec s_new;
  if (p > 0) {
    s_new[0] = fmadd(s[2], j_plus, s[3] * j_perp);
    s_new[1] = fmadd(s[2], j_perp_star, s[3] * j_minus);
    s_new[2] = fmadd(s[0], j_minus, -(s[1] * j_perp));
    s_new[3] = fmadd(-s[0], j_perp_star, s[1] * j_plus);
  }
  else {
    s_new[0] = fmadd(s[2], j_minus, -(s[3] * j_perp_star));
    s_new[1] = fmadd(-s[2], j_perp, s[3] * j_plus);
    s_new[2] = fmadd(s[0], j_plus, s[1] * j_perp_star);
    s_new[3] = fmadd(s[0], j_perp, s[1] * j_minus);
  }
  evt.internal_c0(i, i3,
                  fmadd(s_new[0], coupling_minus, evt.internal_c0(i, i3)));
  evt.internal_c1(i, i3,
                  fmadd(s_new[1], coupling_minus, evt.internal_c1(i, i3)));
  evt.internal_c2(i, i3,
                  fmadd(s_new[2], coupling_plus, evt.internal_c2(i, i3)));
  evt.internal_c3(i, i3,
                  fmadd(s_new[3], coupling_plus, evt.internal_c3(i, i3)));

  const int block {i / HELICITY_BLOCK_SIZE};
  evt.internal_helicity(block, i3, Helicity::unset);
  evt.internal_ptcl(block, i3, p_out);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_fvf_vertex_kernel(
    const event_data& evt, int i, int i1, int i2, int i3, Ptcl_num p,
    C coupling_plus, C coupling_minus)
{
   evaluate_massive_fvf_vertex_kernel(evt, i, i1, i2, i3, p, coupling_plus,
                                      coupling_minus, p);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_qgq_vertex_kernel(const event_data& evt, int i,
                                               int i1, int i2, int i3,
                                               Ptcl_num p, C coupling)
{
  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;

  // Obtain quark spinor s and gluon 4-vector j
  CVec s {evt.internal_c(i, i1)};
  CVec j {evt.internal_c(i, i2)};

  // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
  const Cplx j_plus {j.p_plus()};
  const Cplx j_minus {j.p_minus()};
  const Cplx j_perp {j[1] + C(0,1) * j[2]};
  const Cplx j_perp_star {j[1] - C(0,1) * j[2]};
  CVec s_new;
  if (p > 0) {
    s_new[0] = fmadd(s[2], j_plus, s[3] * j_perp);
    s_new[1] = fmadd(s[2], j_perp_star, s[3] * j_minus);
    s_new[2] = fmadd(s[0], j_minus, -(s[1] * j_perp));
    s_new[3] = fmadd(-s[0], j_perp_star, s[1] * j_plus);
  }
  else {
    s_new[0] = fmadd(s[2], j_minus, -(s[3] * j_perp_star));
    s_new[1] = fmadd(-s[2], j_perp, s[3] * j_plus);
    s_new[2] = fmadd(s[0], j_plus, s[1] * j_perp_star);
    s_new[3] = fmadd(s[0], j_perp, s[1] * j_minus);
  }
  evt.internal_c0(i, i3, fmadd(s_new[0], coupling, evt.internal_c0(i, i3)));
  evt.internal_c1(i, i3, fmadd(s_new[1], coupling, evt.internal_c1(i, i3)));
  evt.internal_c2(i, i3, fmadd(s_new[2], coupling, evt.internal_c2(i, i3)));
  evt.internal_c3(i, i3, fmadd(s_new[3], coupling, evt.internal_c3(i, i3)));

  const int block {i / HELICITY_BLOCK_SIZE};
  evt.internal_helicity(block, i3, Helicity::unset);
  evt.internal_ptcl(block, i3, p);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_ffv_vertex_kernel(const event_data& evt,
                                                       int i, int i1, int i2,
                                                       int i3, C coupling)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h1 {evt.internal_helicity(block, i1)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const Cplx u0 {evt.internal_c0(i, i1)};
  const Cplx u1 {evt.internal_c1(i, i1)};
  const Cplx v0 {evt.internal_c0(i, i2)};
  const Cplx v1 {evt.internal_c1(i, i2)};

  // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
  const Cplx u0v0 {u0 * v0};
  const Cplx u1v1 {u1 * v1};
  const Cplx u0v1 {u0 * v1};
  const Cplx u1v0 {u1 * v0};
  CVec j;
  if (h1 == Helicity::plus) {
    // right-handed
    j[0] = u0v0 + u1v1;
    j[1] = u0v1 + u1v0;
    j[2] = C(0,1) * (u1v0 - u0v1);
    j[3] = u0v0 - u1v1;
  }
  else {
    // left-handed
    j[0] = u0v0 + u1v1;
    j[1] = -(u0v1 + u1v0);
    j[2] = C(0,1) * (u0v1 - u1v0);
    j[3] = u1v1 - u0v0;
  }

  evt.internal_c0(i, i3, fmadd(j[0], coupling, evt.internal_c0(i, i3)));
  evt.internal_c1(i, i3, fmadd(j[1], coupling, evt.internal_c1(i, i3)));
  evt.internal_c2(i, i3, fmadd(j[2], coupling, evt.internal_c2(i, i3)));
  evt.internal_c3(i, i3, fmadd(j[3], coupling, evt.internal_c3(i, i3)));

  evt.internal_helicity(block, i3, Helicity::unset);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_ffv_vertex_kernel(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                Ptcl_num p3)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h1 {evt.internal_helicity(block, i1)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const Cplx u0 {evt.internal_c0(i, i1)};
  const Cplx u1 {evt.internal_c1(i, i1)};
  const Cplx v0 {evt.internal_c0(i, i2)};
  const Cplx v1 {evt.internal_c1(i, i2)};

  // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
  const Cplx u0v0 {u0 * v0};
  const Cplx u1v1 {u1 * v1};
  const Cplx u0v1 {u0 * v1};
  const Cplx u1v0 {u1 * v0};
  CVec j;
  if (h1 == Helicity::plus) {
    j[0] = u0v0 + u1v1;
    j[1] = u0v1 + u1v0;
    j[2] = C(0,1) * (u1v0 - u0v1);
    j[3] = u0v0 - u1v1;
  }
  else {
    j[0] = u0v0 + u1v1;
    j[1] = -(u0v1 + u1v0);
    j[2] = C(0,1) * (u0v1 - u1v0);
    j[3] = u1v1 - u0v0;
  }

  // NOTE: No additional coupling factor present.

  evt.internal_c0(i, i3, evt.internal_c0(i, i3) + j[0]);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) + j[1]);
  evt.internal_c2(i, i3, evt.internal_c2(i, i3) + j[2]);
  evt.internal_c3(i, i3, evt.internal_c3(i, i3) + j[3]);

  evt.internal_helicity(block, i3, Helicity::unset);
  evt.internal_ptcl(block, i3, p3);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_ffv_vertex_kernel(const event_data& evt, int i,
                                               int i1, int i2, int i3, Ptcl_num p3)
{
  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const CVec u {evt.internal_c(i, i1)};
  const CVec v {evt.internal_c(i, i2)};

  // Cf. Sherpa/METOOLS/Vertices/FFV_LC.C
  const Cplx u3v1 {u[3] * v[1]};
  const Cplx u2v0 {u[2] * v[0]};
  const Cplx u2v1 {-u[2] * v[1]};
  const Cplx u3v0 {-u[3] * v[0]};

  const Cplx u0v2 {u[0] * v[2]};
  const Cplx u1v3 {u[1] * v[3]};
  const Cplx u0v3 {u[0] * v[3]};
  const Cplx u1v2 {u[1] * v[2]};

  CVec j;
  j[0] = u3v1 + u2v0 + u0v2 + u1v3;
  j[1] = u2v1 + u3v0 + u0v3 + u1v2;
  j[2] = -C(0,1) * (u2v1 - u3v0 + u0v3 - u1v2);
  j[3] = u3v1 - u2v0 + u0v2 - u1v3;

  // NOTE: No additional coupling factor present.

  evt.internal_c0(i, i3, evt.internal_c0(i, i3) + j[0]);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) + j[1]);
  evt.internal_c2(i, i3, evt.internal_c2(i, i3) + j[2]);
  evt.internal_c3(i, i3, evt.internal_c3(i, i3) + j[3]);

  const int block {i / HELICITY_BLOCK_SIZE};
  evt.internal_helicity(block, i3, Helicity::unset);
  evt.internal_ptcl(block, i3, p3);
}

template<typename event_data>
PEPPER_HOST_NOINLINE KOKKOS_INLINE_FUNCTION void evaluate_gggg_vertex_kernel(const event_data& evt, int i, int i1,
                                        int i2, int i3, int i4)
{
  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  CVec ja {evt.internal_c(i, i1)};
  CVec jb {evt.internal_c(i, i2)};
  CVec jc {evt.internal_c(i, i3)};

  // Adds j = 2 (ja jc) jb - (ja jb) jc - (jc jb) ja to the outgoing current.
  // NOTE: No additional coupling factor present.
  const Cplx x {2.0 * (ja * jc)};
  const Cplx y {ja * jb};
  const Cplx z {jc * jb};
  CVec c {evt.internal_c(i, i4)};
  for (int k {0}; k < 4; ++k)
    c[k] = fmadd(-z, ja[k], fmadd(-y, jc[k], fmadd(x, jb[k], c[k])));
  evt.set_internal_c(i, i4, c);

  constexpr auto _GLUON = GLUON;
  const int block {i / HELICITY_BLOCK_SIZE};
  evt.internal_helicity(block, i4, Helicity::unset);
  evt.internal_ptcl(block, i4, _GLUON);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_boson_propagator_kernel(const event_data& evt,
                                                                      int i, int i1,
                                                                      int i1prime
)
{  // Evaluate propagator of the i'th event, for the i1'th internal momentum, and
  // multiply the result to the i1prime'th internal current. Usually, i1 =
  // i1prime, but we use i1 != i1prime for the simultaneous evaluation of the
  // Z/boson propagator, where i1prime is the auxiliary photon current index.
  using Real = typename event_data::Real;
  using Vec = typename event_data::Vec;
  Vec mom {evt.internal_p(i, i1)};
  Real prop {1.0 / mom.abs2()};
  evt.internal_c0(i, i1prime, evt.internal_c0(i, i1prime) * prop);
  evt.internal_c1(i, i1prime, evt.internal_c1(i, i1prime) * prop);
  evt.internal_c2(i, i1prime, evt.internal_c2(i, i1prime) * prop);
  evt.internal_c3(i, i1prime, evt.internal_c3(i, i1prime) * prop);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_boson_propagator_kernel(const event_data& evt,
                                                                      int i, int i1)
{
  evaluate_massless_boson_propagator_kernel(evt, i, i1, i1);
}


template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_boson_propagator_kernel(const event_data& evt,
                                                     int i, int i1,
                                                     C complex_mass2)
{
  using Vec = typename event_data::Vec;
  using Cplx = typename event_data::Cplx;
  const Vec mom {evt.internal_p(i, i1)};
  // Spelled out, as no operator- exists for a SIMD real and a C.
  const Cplx prop {1.0 / Cplx(mom.abs2() - complex_mass2.real(),
                              -complex_mass2.imag())};
  evt.internal_c0(i, i1, evt.internal_c0(i, i1) * prop);
  evt.internal_c1(i, i1, evt.internal_c1(i, i1) * prop);
  evt.internal_c2(i, i1, evt.internal_c2(i, i1) * prop);
  evt.internal_c3(i, i1, evt.internal_c3(i, i1) * prop);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_quark_propagator_kernel(const event_data& evt,
                                                      int i, int i1, Ptcl_num p)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h {evt.internal_helicity(block, i1)};

  using Real = typename event_data::Real;
  using Vec = typename event_data::Vec;
  using Cplx = typename event_data::Cplx;
  const Vec mom {evt.internal_p(i, i1)};
  const Cplx prefac {Cplx(0.0, 1.0) / mom.abs2()};
  const Real p_plus {mom.p_plus()};
  const Real p_minus {mom.p_minus()};
  const Cplx p_perp {mom[1] + Cplx(0.0, 1.0) * mom[2]};
  const Cplx p_perp_star {conj(p_perp)};
  const Cplx s0 {evt.internal_c0(i, i1)};
  const Cplx s1 {evt.internal_c1(i, i1)};
  Cplx upper, lower;
  if (p > 0) {
    // ubar * pslash
    if (h == Helicity::plus) {
      upper = fmadd(s0, p_plus, s1 * p_perp);
      lower = fmadd(s0, p_perp_star, s1 * p_minus);
    }
    else {
      upper = fmadd(s0, p_minus, -(s1 * p_perp));
      lower = fmadd(-s0, p_perp_star, s1 * p_plus);
    }
  }
  else {
    // (-pslash) * v
    if (h == Helicity::plus) {
      upper = fmadd(-s0, p_minus, s1 * p_perp_star);
      lower = fmadd(s0, p_perp, -(s1 * p_plus));
    }
    else {
      upper = fmadd(-s0, p_plus, -(s1 * p_perp_star));
      lower = fmadd(-s0, p_perp, -(s1 * p_minus));
    }
  }
  evt.internal_c0(i, i1,prefac * upper);
  evt.internal_c1(i, i1,prefac * lower);
  evt.internal_c2(i, i1,0.0);
  evt.internal_c3(i, i1,0.0);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massive_quark_propagator_kernel(const event_data& evt,
                                                     int i, int i1, Ptcl_num p,
                                                     C complex_mass2)
{
  const C complex_mass {Complex::sqrt(complex_mass2)};

  using Real = typename event_data::Real;
  using Vec = typename event_data::Vec;
  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const Vec mom {evt.internal_p(i, i1)};
  // Spelled out, as no operator- exists for a SIMD real and a C.
  const Cplx prefac {C(0,1) / Cplx(mom.abs2() - complex_mass2.real(),
                                   -complex_mass2.imag())};
  const Real p_plus {mom.p_plus()};
  const Real p_minus {mom.p_minus()};
  const Cplx p_perp {mom[1] + Cplx(0.0, 1.0) * mom[2]};
  const Cplx p_perp_star {conj(p_perp)};
  CVec s {evt.internal_c(i, i1)};
  CVec j;
  if (p > 0) {
    j[0] = fmadd(s[2], p_plus, s[3] * p_perp);
    j[1] = fmadd(s[2], p_perp_star, s[3] * p_minus);
    j[2] = fmadd(s[0], p_minus, -(s[1] * p_perp));
    j[3] = fmadd(-s[0], p_perp_star, s[1] * p_plus);
  }
  else {
    j[0] = fmadd(-s[2], p_minus, s[3] * p_perp_star);
    j[1] = fmadd(s[2], p_perp, -(s[3] * p_plus));
    j[2] = fmadd(-s[0], p_plus, -(s[1] * p_perp_star));
    j[3] = fmadd(-s[0], p_perp, -(s[1] * p_minus));
  }
  for (int k {0}; k < 4; ++k)
    j[k] = fmadd(s[k], complex_mass, j[k]);
  evt.set_internal_c(i, i1, j * prefac);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void update_matrix_element_kernel(const event_data& evt, int i,
                                         int qcd_perm_idx, double perm_sign,
                                         int final_idx, Ptcl_num pb,
                                         bool should_resolve_helicity,
                                         const sm_properties& smprops)
{
  if (evt.none_live(i))
    return;

  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity final_h {evt.helicity(block, final_idx)};
  Helicity h_for_access {final_h};
  if (!should_resolve_helicity) {
    // To access currents with sampled helicities, we need to use unset.
    h_for_access = Helicity::unset;
  }

  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity(block, last_idx)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const CVec ja {evt.internal_c(i, last_idx)};
  const CVec jb {evt.c(i, final_idx, h_for_access)};
  Cplx me {0.0};
  if (pb != GLUON) {
    if (smprops.mass(pb) == 0.0) {
      if (final_h != last_h)
        me = fmadd(ja[0], jb[0], ja[1] * jb[1]);
    }
    else {
      me = fmadd(ja[3], jb[3],
                 fmadd(ja[2], jb[2], fmadd(ja[0], jb[0], ja[1] * jb[1])));
    }
  }
  else {
    me = ja * jb;
  }
  evt.add_me(i, qcd_perm_idx, perm_sign * me);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void update_matrix_element_with_cached_summing_kernel(
    const event_data& evt, int i, int qcd_perm_idx, double perm_sign,
    int final_idx, Ptcl_num pb,
    const sm_properties& smprops)
{
  if (evt.none_live(i))
    return;

  const int block {i / HELICITY_BLOCK_SIZE};
  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity(block, last_idx)};

  using Cplx = typename event_data::Cplx;
  using CVec = typename event_data::CVec;
  const CVec ja {evt.internal_c(i, last_idx)};
  const CVec jb_minus {evt.c(i, final_idx, Helicity::minus)};
  const CVec jb_plus {evt.c(i, final_idx, Helicity::plus)};
  Cplx me_minus {0.0, 0.0};
  Cplx me_plus {0.0, 0.0};
  if (pb != GLUON) {
    if (smprops.mass(pb) == 0.0) {
      if (Helicity::minus != last_h) {
        me_minus = fmadd(ja[0], jb_minus[0], ja[1] * jb_minus[1]);
      }
      else {
        me_plus = fmadd(ja[0], jb_plus[0], ja[1] * jb_plus[1]);
      }
    }
    else {
      me_plus = fmadd(ja[3], jb_plus[3],
                      fmadd(ja[2], jb_plus[2],
                            fmadd(ja[0], jb_plus[0], ja[1] * jb_plus[1])));
      me_minus = fmadd(ja[3], jb_minus[3],
                       fmadd(ja[2], jb_minus[2],
                             fmadd(ja[0], jb_minus[0], ja[1] * jb_minus[1])));
    }
  }
  else {
    me_plus = ja * jb_plus;
    me_minus = ja * jb_minus;
  }
  evt.add_me(i, qcd_perm_idx, perm_sign * me_plus);
  evt.add_alt_me(i, qcd_perm_idx, perm_sign * me_minus);
}

KOKKOS_INLINE_FUNCTION C fzf_coupling(Ptcl_num p, Helicity hel,
                                      const sm_properties& smprops)
{
  const double p_charge {smprops.charge(std::abs(p))};
  if ((p > 0) ^ (hel == Helicity::minus)) {
    // right-handed current
    return -C(0, 1) * p_charge * smprops.stripped_g_zff_right();
  }
  // left-handed current
  const double weak_isospin {p_charge < 0 ? -0.5 : 0.5};
  return C(0, 1) * (p_charge * smprops.stripped_g_zff_left_1() +
                    weak_isospin * smprops.stripped_g_zff_left_2());
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_fzf_vertex(const event_data& evt, int i,
                                              int i1, int i2, int i3,
                                              Ptcl_num p,
                                              const sm_properties& smprops)
{
  if (smprops.mass(p) != 0.0) {
    evaluate_massive_fvf_vertex_kernel(
        evt, i, i1, i2, i3, p, fzf_coupling(p, Helicity::plus, smprops),
        fzf_coupling(p, Helicity::minus, smprops));
    return;
  }
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity hel {evt.internal_helicity(block, i1)};
  evaluate_fvf_vertex_kernel(evt, i, i1, i2, i3, p,
                             fzf_coupling(p, hel, smprops));
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_fwf_vertex(const event_data& evt, int i,
                                              int i1, int i2, int i3,
                                              Ptcl_num p,
                                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const C coupling {C(0, 1) * smprops.stripped_g_wff()};

  // currently tested to avoid issues with flavour changes between b's and
  // tops, where one could try to compute b -- W -- t final states with
  // massless b's and massive tops. This does not work because we would have to
  // change weyl to diract spinors which is not implemented
  // (and probably does not make sense physically)
  if (smprops.mass(p) != 0.0 && smprops.mass(su2_partner(p)) != 0.0) {
    // Only the left-handed chirality couples to the W. Pass su2_partner(p)
    // directly so internal_ptcl(block, i3) is written once with the outgoing
    // flavour instead of transiently writing `p` (cf. GitLab issue #24).
    const bool plus_is_right_handed {p > 0};
    evaluate_massive_fvf_vertex_kernel(
        evt, i, i1, i2, i3, p, plus_is_right_handed ? C {0.0, 0.0} : coupling,
        plus_is_right_handed ? coupling : C {0.0, 0.0}, su2_partner(p));
    return;
  }

  const Helicity hel {evt.internal_helicity(block, i1)};
  if ((p > 0) ^ (hel == Helicity::minus)) {
    // right-handed current
    return;
  }
  // left-handed current: write su2_partner(p) in a single store
  evaluate_fvf_vertex_kernel(evt, i, i1, i2, i3, p, coupling, su2_partner(p));
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_fvf_vertex(const event_data& evt, int i, int i1, int i2,
                                int i3, Ptcl_num p1, Ptcl_num p2,
                                const sm_properties& smprops)
{
  // For additional minus sign depending on the ordering, see (A.1c) in
  // arXiv:1507.00332v3. For photons, there is no such minus sign, since it is
  // an artifact of colour ordering.
  C coupling {0.0, 1.0};
  bool should_swap {false};
  if (p2 == GLUON) {
    if (p1 > 0)
      coupling *= -1.0;
  }
  else if (p1 == GLUON) {
    should_swap = true;
    if (p2 < 0)
      coupling *= -1.0;
  }
  else if (is_neutral_ew_gauge_boson(p1) || is_charged_ew_gauge_boson(p1)) {
    should_swap = true;
  }
  if (should_swap) {
    // Reorder to put the vector boson at position 2
    Complex::swap(i1, i2);
    Complex::swap(p1, p2);
  }
  if (p2 == PHOTON_AND_Z) {
    // First treat the Z, as usual.
    evaluate_fzf_vertex(evt, i, i1, i2, i3, p1, smprops);

    // Now treat the photon, where i2prime is used instead of i2. At i2prime we
    // stored the ffv * propagator current of the photon in evaluate_ffv_vertex.
    // Note that the same i3 is used as for the Z, i.e. the result is added to
    // the same outgoing index.
    const int i2prime {evt.auxiliary_photon_current_idx(i2)};
    coupling *= smprops.charge(std::abs(p1));
    if (smprops.mass(p1) == 0.0) {
      evaluate_massless_qgq_vertex_kernel(evt, i, i1, i2prime, i3, p1,
                                          coupling);
    }
    else {
      evaluate_massive_qgq_vertex_kernel(evt, i, i1, i2prime, i3, p1, coupling);
    }
  }
  else if (p2 == Z) {
    evaluate_fzf_vertex(evt, i, i1, i2, i3, p1, smprops);
  }
  else if (std::abs(p2) == W) {
    evaluate_fwf_vertex(evt, i, i1, i2, i3, p1, smprops);
  }
  else {
    if (p2 == PHOTON) {
      // TODO: Should we not multiply by charge(p1) here, to take into account
      // the opposite charge of antiparticles? But then the result is not
      // correct anymore.
      coupling *= smprops.charge(std::abs(p1));
    }
    const double m {smprops.mass(p1)};
    if (m == 0.0) {
      evaluate_massless_qgq_vertex_kernel(evt, i, i1, i2, i3, p1, coupling);
    }
    else {
      evaluate_massive_qgq_vertex_kernel(evt, i, i1, i2, i3, p1, coupling);
  }
  }
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_ffz_vertex(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                double charge,
                                                double weak_isospin,
                                                const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h1 {evt.internal_helicity(block, i1)};
  const Helicity h2 {evt.internal_helicity(block, i2)};
  if (h1 == h2) {
    return;
  }

  C coupling;
  if (h1 == Helicity::plus) {
    // right-handed current
    coupling = 1.0 * charge * smprops.stripped_g_zff_right();
  }
  else {
    // left-handed current
    coupling = -1.0 * (charge * smprops.stripped_g_zff_left_1() +
                       weak_isospin * smprops.stripped_g_zff_left_2());
  }

  evaluate_ffv_vertex_kernel(evt, i, i1, i2, i3, coupling);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_ffw_vertex(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                const sm_properties& smprops)
{ 
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h1 {evt.internal_helicity(block, i1)};
  const Helicity h2 {evt.internal_helicity(block, i2)};
  if (h1 == h2 || h1 == Helicity::plus) {
    return;
  }

  const double charge {1};
  C coupling {-1.0 * charge * smprops.stripped_g_wff()};
  evaluate_ffv_vertex_kernel(evt, i, i1, i2, i3, coupling);
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_massless_ffv_vertex(const event_data& evt,
                                                       int i, int i1, int i2,
                                                       int i3, Ptcl_num p3)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Helicity h1 {evt.internal_helicity(block, i1)};
  const Helicity h2 {evt.internal_helicity(block, i2)};
  if (h1 == h2) {
    return;
  }
  evaluate_massless_ffv_vertex_kernel(evt, i, i1, i2, i3, p3);
}

template <typename event_data>
KOKKOS_INLINE_FUNCTION void
evaluate_ffv_vertex(const event_data& evt, int i, int i1, int i2, int i3,
                    Ptcl_num p1, Ptcl_num p2,
                    Ptcl_num active_neutral_gauge_boson,
                    const sm_properties& smprops)
{
  constexpr Ptcl_num d_NO_PTCL {NO_PTCL};
  constexpr Ptcl_num d_PHOTON_AND_Z {PHOTON_AND_Z};
  constexpr Ptcl_num d_Z {Z};
  constexpr Ptcl_num d_W {W};

  Ptcl_num p3 {d_NO_PTCL};
  if (is_quark(p1))
    p3 = GLUON;
  else if (is_neutrino(p1) && is_neutrino(p2)) {
    p3 = Z;
  }
  else if (is_neutrino(p1) || is_neutrino(p2))
    p3 = W;
  else if (p1 == -p2)
    p3 = active_neutral_gauge_boson;

  if (p3 == d_PHOTON_AND_Z) {
    // We use the standard i3 current to evaluate the Z vertex; the Z propagator
    // will be added as usual after calculating all vertices.
    const int block {i / HELICITY_BLOCK_SIZE};
    const Helicity h1 {evt.internal_helicity(block, i1)};
    const Helicity h2 {evt.internal_helicity(block, i2)};
    if (h1 != h2) {
      evaluate_ffz_vertex(evt, i, i1, i2, i3, -1.0, -0.5, smprops);
      evt.internal_ptcl(block, i3, d_PHOTON_AND_Z);

      // Evaluate the photon vertex into the auxiliary current i3prime. The photon
      // propagator is NOT applied here: like the Z current in i3, this auxiliary
      // current can receive contributions from several vertices when the neutral
      // boson is formed from built-up fermion currents (i.e. at m > 1). All
      // contributions must accumulate before the single 1/p^2 propagator is
      // applied; applying it per contribution would (wrongly) propagate earlier
      // contributions multiple times. The massless photon propagator is therefore
      // applied once, alongside the Z propagator, in evaluate_propagator; the
      // auxiliary current is added to the Z current (in i3) at the fvf vertex.
      const int i3prime {evt.auxiliary_photon_current_idx(i3)};
      evaluate_massless_ffv_vertex(evt, i, i1, i2, i3prime, PHOTON);
    } else {
      evt.internal_ptcl(block, i3, d_NO_PTCL);
    }
  }
  else if (p3 == d_Z) {
    const int block {i / HELICITY_BLOCK_SIZE};
    const Helicity h1 {evt.internal_helicity(block, i1)};
    const Helicity h2 {evt.internal_helicity(block, i2)};
    if (h1 != h2) {
      if (is_neutrino(p1)) {
        evaluate_ffz_vertex(evt, i, i1, i2, i3, 0.0, 0.5, smprops);
      }
      else {
        evaluate_ffz_vertex(evt, i, i1, i2, i3, -1.0, -0.5, smprops);
      }
      // Set particle type once here (see https://gitlab.com/spice-mc/pepper/-/issues/24).
      evt.internal_ptcl(block, i3, d_Z);
    }
  }
  else if (p3 == d_W) {
    const int block {i / HELICITY_BLOCK_SIZE};
    const Helicity h1 {evt.internal_helicity(block, i1)};
    const Helicity h2 {evt.internal_helicity(block, i2)};
    if (h1 != h2 && h1 != Helicity::plus) {
      evaluate_ffw_vertex(evt, i, i1, i2, i3, smprops);
      const double charge {smprops.charge(p1) + smprops.charge(p2)};
      evt.internal_ptcl(block, i3, (charge > 0.0) ? d_W : -d_W);
    }
  }
  else {
    const double m {smprops.mass(p1)};
    if (m == 0.0) {
      evaluate_massless_ffv_vertex(evt, i, i1, i2, i3, p3);
    }
    else {
      evaluate_massive_ffv_vertex_kernel(evt, i, i1, i2, i3, p3);
    }
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_3_vertex(const event_data& evt, int i, int i1, int i2,
                              int i3, const Ptcl_num active_neutral_gauge_boson,
                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  Ptcl_num p1 {evt.internal_ptcl(block, i1)};
  Ptcl_num p2 {evt.internal_ptcl(block, i2)};

  if (p1 == GLUON && p2 == GLUON) {
    evaluate_ggg_vertex_kernel(evt, i, i1, i2, i3);
  }
  else if ((p1 == GLUON && is_quark(p2)) || (p2 == GLUON && is_quark(p1)) ||
           (is_neutral_ew_gauge_boson(p1) && is_fermion(p2)) ||
           (is_neutral_ew_gauge_boson(p2) && is_fermion(p1)) ||
           (((std::abs(p2) == W && is_fermion(p1)) ||
             (std::abs(p1) == W && is_fermion(p2))) &&
            ((smprops.charge(p1) < 0) ^ (smprops.charge(p2) < 0)))) {
    evaluate_fvf_vertex(evt, i, i1, i2, i3, p1, p2, smprops);
  }
  else if ((p1 > 0 && p1 == -p2) || (is_lepton(p1) && su2_partner(p1) == antiparticle(p2))) {
    evaluate_ffv_vertex(evt, i, i1, i2, i3, p1, p2, active_neutral_gauge_boson,
                        smprops);
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_4_vertex(const event_data& evt, int i,
                                            int i1, int i2, int i3, int i4)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const Ptcl_num p1 {evt.internal_ptcl(block, i1)};
  const Ptcl_num p2 {evt.internal_ptcl(block, i2)};
  const Ptcl_num p3 {evt.internal_ptcl(block, i3)};

  if (p1 == GLUON && p2 == GLUON && p3 == GLUON) {
    // Gluon-gluon-gluon vertex
    evaluate_gggg_vertex_kernel(evt, i, i1, i2, i3, i4);
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void evaluate_propagator(const event_data& evt, int i,
                                              int i1,
                                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  Ptcl_num p {evt.internal_ptcl(block, i1)};
  if (p == PHOTON_AND_Z) {
    // For the photon/Z case the photon lives in the auxiliary current. Its
    // (massless) propagator is applied here, once, after all contributions to
    // the current have accumulated. The Z part in i1 is handled below.
    evaluate_massless_boson_propagator_kernel(
        evt, i, i1, evt.auxiliary_photon_current_idx(i1));
    p = Z;
  }
  const double m {smprops.mass(p)};
  if (m == 0.0) {
    if (is_boson(p)) {
      evaluate_massless_boson_propagator_kernel(evt, i, i1);
    }
    else {
      evaluate_massless_quark_propagator_kernel(evt, i, i1, p);
    }
  }
  else {
    const C complex_mass2 {m * m, -m * smprops.width(p)};
    if (is_boson(p)) {
      evaluate_massive_boson_propagator_kernel(evt, i, i1, complex_mass2);
    }
    else {
      evaluate_massive_quark_propagator_kernel(evt, i, i1, p, complex_mass2);
    }
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION void perform_kernel(const event_data& evt, const int& i,
                           const int& min_row,
                           const int& min_column, const Ptcl_num& active_neutral_gauge_boson,
                           const sm_properties& smprops)
{
  if (evt.none_live(i))
    return;

  // Iterate diagonals of the current matrix.
  for (int m {1}; m < evt.n_ptcl; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < evt.n_ptcl - m - 1; k++) {

      // Ignore currents that should be left intact.
      if (is_readonly(m, k, evt.n_ptcl, min_row, min_column))
        continue;

      const int current {index(k, k + m, evt.n_ptcl)};

      // Iterate possible three vertices.
      for (int i1 {k}; i1 < k + m; i1++) {
        const int idx1 {index(k, i1, evt.n_ptcl)};
        evaluate_3_vertex(evt, i, idx1, index(i1 + 1, k + m, evt.n_ptcl),
                          current, active_neutral_gauge_boson, smprops);
        
        // Iterate possible four vertices.
        for (int i2 {i1 + 1}; i2 < k + m; i2++) {
          evaluate_4_vertex(evt, i, idx1, index(i1 + 1, i2, evt.n_ptcl),
                            index(i2 + 1, k + m, evt.n_ptcl), current);
        }
      }

      const int block {i / HELICITY_BLOCK_SIZE};
      if (evt.internal_ptcl(block, current) == NO_PTCL)
        continue;
      if (m < evt.n_ptcl - 2)
        evaluate_propagator(evt, i, current, smprops);
    }
  }
}

#endif
