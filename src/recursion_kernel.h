/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_RECURSION_KERNEL_H
#define PEPPER_RECURSION_KERNEL_H

#include "event_handle.h"
#include "helicity.h"
#include "kernel_macros.h"
#include "local_recursion.h"
#include "math.h"
#include "permutations.h"
#include "recursion.h"
#include "recursion_plan.h"
#include "sm.h"

template <typename Permutations_t, typename event_data>
inline void
prepare_momenta_kernel(const event_data& evt, int i, int perm_idx,
                       const Permutations_t& perm, const int& perm_size,
                       const std::uint64_t* mom_mask = nullptr)
{
  if (evt.w(i) == 0.0)
    return;

  // Copy external momenta into internal momentum storage re-ordered according
  // to the permutation, leaving out the momentum of the particle which takes
  // part in the final contraction only. Then calculate all partial sums.
  for (int to {0}; to < evt.n_ptcl - 1; ++to) {
    const int from {perm[perm_idx * perm_size + (to + 1)]};
    evt.internal_e(i, to, evt.e(i, from));
    evt.internal_px(i, to, evt.px(i, from));
    evt.internal_py(i, to, evt.py(i, from));
    evt.internal_pz(i, to, evt.pz(i, from));
  }

  // Calculate internal momenta sums.
  // If a per-permutation bitmask of needed slots is provided (derived from
  // the static vertex schedule), skip slots nothing reads. Slots not needed
  // here are guaranteed not to be inputs of any needed slot (the mask is
  // transitively closed), so skipping them is transparent.
  const std::uint64_t mom_mask_v {mom_mask ? mom_mask[perm_idx] : ~std::uint64_t{0}};
  for (int diag {0}, from2 {1}, to {evt.n_ptcl - 1}; diag < evt.n_ptcl - 2; ++diag) {
    // diag gives the diagonal of the "current matrix", with 0 being the main
    // diagonal, 1 the first side diagonal, etc.
    // Pick first index from main diagonal.
    for (int from1 {0}; from1 < evt.n_ptcl - 2 - diag; from1++, from2++, to++) {
      if ((mom_mask_v >> to) & 1ull) {
        evt.internal_e(i, to, evt.internal_e(i, from1) + evt.internal_e(i, from2));
        evt.internal_px(i, to, evt.internal_px(i, from1) + evt.internal_px(i, from2));
        evt.internal_py(i, to, evt.internal_py(i, from1) + evt.internal_py(i, from2));
        evt.internal_pz(i, to, evt.internal_pz(i, from1) + evt.internal_pz(i, from2));
      }
    }
    from2++;
  }
}
DEFINE_CUDA_KERNEL_NARGS_3(prepare_momenta_kernel, int, perm_idx,
                           const Permutations_t&, perm, const int&, perm_size)

template<typename Permutations_t, typename event_data>
inline void
prepare_currents_kernel(const event_data& evt, const int& i,const int& perm_idx,
                        const bool& should_resolve_helicity,
                        const Permutations_t& perm,
                        const int& perm_size,
                        const sm_properties& smprops,
                        const std::uint64_t* cur_mask = nullptr)
{
  if (evt.w(i) == 0.0)
    return;

  // Copy external helicity states into internal current storage re-ordered
  // according to the permutation, leaving out the state of the particle which
  // takes part in the final contraction only. This is very similar to copying
  // the external momenta. The only difference is that in case of helicity
  // summing, we must copy the correct state according to the current helicity
  // configuration. Also copy the particle type.
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  // If a per-permutation current-slot mask is provided (plan mode), skip
  // copying helicity/ptcl/current data for slots no op of this permutation
  // ever reads. Slots skipped here are guaranteed dead for this permutation.
  const std::uint64_t cur_mask_v {cur_mask ? cur_mask[perm_idx] : ~std::uint64_t{0}};
  for (int to {0}; to < evt.n_ptcl - 1; ++to) {
    if (cur_mask && !((cur_mask_v >> to) & 1ull))
      continue;
    const int from {perm[perm_idx * perm_size + (to + 1)]};
    const Helicity hel {evt.helicity(block, from)};
    evt.internal_helicity_at(ibase, to, hel);
    Helicity h_for_access {hel};
    if (!should_resolve_helicity) {
      // To access currents with sampled helicities, we need to use unset.
      h_for_access = Helicity::unset;
    }
    const Ptcl_num ptcl {evt.ptcl(from)};
    evt.internal_ptcl_at(ibase, to, ptcl);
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
DEFINE_CUDA_KERNEL_NARGS_5(prepare_currents_kernel, const int&, perm_idx,
                           const bool&, should_resolve_helicity,
                           const Permutations_t&, perm, const int&, perm_size,
                           const sm_properties&, smprops)

// The external state of one event is invariant across all QCD groups and all
// QED permutations of a Fused_qcd_group_set. Keep it in per-work-item storage
// so the permutation loops only read local state. The copy/sum order below is
// identical to prepare_momenta_kernel/prepare_currents_kernel; only redundant
// global loads are removed.
template <int N>
struct Local_external_state {
  Vec4 p[N];
  CVec4 c[N];
  Helicity hel[N];
  Ptcl_num ptcl[N];
  bool massless[N];
};

template <int N, typename event_data>
inline void load_local_external_state(
    const event_data& evt, int i, const bool should_resolve_helicity,
    const sm_properties& smprops, Local_external_state<N>& ext)
{
  const int block {i / HELICITY_BLOCK_SIZE};
#pragma unroll
  for (int k {0}; k < N; ++k) {
    ext.p[k] = Vec4 {evt.e(i, k), evt.px(i, k), evt.py(i, k), evt.pz(i, k)};
    ext.hel[k] = evt.helicity(block, k);
    ext.ptcl[k] = evt.ptcl(k);
    ext.massless[k] = (smprops.mass(ext.ptcl[k]) == 0.0);
    const Helicity h_for_access {should_resolve_helicity ? ext.hel[k]
                                                         : Helicity::unset};
    if (ext.ptcl[k] == GLUON) {
      ext.c[k] = evt.c(i, k, h_for_access);
    }
    else {
      ext.c[k][0] = evt.c0(i, k, h_for_access);
      ext.c[k][1] = evt.c1(i, k, h_for_access);
      if (ext.massless[k]) {
        ext.c[k][2] = C(0.0, 0.0);
        ext.c[k][3] = C(0.0, 0.0);
      }
      else {
        ext.c[k][2] = evt.c2(i, k, h_for_access);
        ext.c[k][3] = evt.c3(i, k, h_for_access);
      }
    }
  }
}

// Accumulate the final current contraction using the external state that is
// already cached per work-item. This is algebraically and bitwise identical
// to accumulate_matrix_element() for the non-cached-summing path, but avoids
// re-reading the final external helicity, current, and mass from global
// memory for every QED permutation.
template <int N, typename event_data>
inline void accumulate_matrix_element_from_external(
    const event_data& evt, int i, double perm_sign,
    int final_idx, Ptcl_num pb, const Local_external_state<N>& ext,
    double& acc_re, double& acc_im)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};
  const CVec4 ja {evt.internal_c(i, last_idx)};
  const CVec4 jb {ext.c[final_idx]};
  C me {0.0};
  if (pb != GLUON) {
    if (ext.massless[final_idx]) {
      if (ext.hel[final_idx] != last_h)
        me = ja[0] * jb[0] + ja[1] * jb[1];
    }
    else {
      me = ja[0] * jb[0] + ja[1] * jb[1] + ja[2] * jb[2] + ja[3] * jb[3];
    }
  }
  else {
    me = ja * jb;
  }
  acc_re = acc_re + perm_sign * me.real();
  acc_im = acc_im + perm_sign * me.imag();
}

template <int N, typename Permutations_t, typename LocalState>
inline void prepare_momenta_local_cached(
    LocalState& loc, int i, int perm_idx,
    const Permutations_t& perm, const int& perm_size,
    const Local_external_state<N>& ext, const std::uint64_t* mom_mask)
{
  const std::uint64_t mom_mask_v {mom_mask ? mom_mask[perm_idx]
                                           : ~std::uint64_t {0}};
#pragma unroll
  for (int to {0}; to < N - 1; ++to) {
    if (mom_mask && !((mom_mask_v >> to) & 1ull))
      continue;
    const int from {perm[perm_idx * perm_size + (to + 1)]};
    loc.p_arr[to] = ext.p[from];
  }
  for (int diag {0}, from2 {1}, to {N - 1}; diag < N - 2; ++diag) {
    for (int from1 {0}; from1 < N - 2 - diag; from1++, from2++, to++) {
      if ((mom_mask_v >> to) & 1ull) {
        loc.internal_e(i, to,
                       loc.internal_e(i, from1) + loc.internal_e(i, from2));
        loc.internal_px(i, to,
                        loc.internal_px(i, from1) + loc.internal_px(i, from2));
        loc.internal_py(i, to,
                        loc.internal_py(i, from1) + loc.internal_py(i, from2));
        loc.internal_pz(i, to,
                        loc.internal_pz(i, from1) + loc.internal_pz(i, from2));
      }
    }
    from2++;
  }
}

template <int N, typename Permutations_t, typename LocalState>
inline void prepare_currents_local_cached(
    LocalState& loc, int i, int perm_idx,
    const Permutations_t& perm, const int& perm_size,
    const Local_external_state<N>& ext, const std::uint64_t* cur_mask)
{
  const int block {loc.block};
  const int ibase {loc.internal_base(block)};
  const std::uint64_t cur_mask_v {cur_mask ? cur_mask[perm_idx]
                                           : ~std::uint64_t {0}};
#pragma unroll
  for (int to {0}; to < N - 1; ++to) {
    if (cur_mask && !((cur_mask_v >> to) & 1ull))
      continue;
    const int from {perm[perm_idx * perm_size + (to + 1)]};
    const Helicity hel {ext.hel[from]};
    loc.internal_helicity_at(ibase, to, hel);
    const Ptcl_num ptcl {ext.ptcl[from]};
    loc.internal_ptcl_at(ibase, to, ptcl);
    if (ptcl == GLUON) {
      loc.set_internal_c(i, to, ext.c[from]);
    }
    else {
      loc.internal_c0(i, to, ext.c[from][0]);
      loc.internal_c1(i, to, ext.c[from][1]);
      if (ext.massless[from]) {
        loc.internal_c2(i, to, C(0.0, 0.0));
        loc.internal_c3(i, to, C(0.0, 0.0));
      }
      else {
        loc.internal_c2(i, to, ext.c[from][2]);
        loc.internal_c3(i, to, ext.c[from][3]);
      }
    }
  }
}

// Fused form of prepare_momenta_local_cached() +
// prepare_currents_local_cached().  Both source loops walk the same N-1
// permuted external slots, so sharing the permutation lookup and the unrolled
// loop removes one index load and one loop per slot.  The momentum and
// current arrays are independent, and the momentum-sum recurrence still runs
// after all external copies in exactly the original order, so the local state
// is bitwise identical to the two separate calls.
template <int N, typename Permutations_t, typename LocalState>
inline void prepare_local_inputs_cached(
    LocalState& loc, int i, int perm_idx,
    const Permutations_t& perm, const int& perm_size,
    const Local_external_state<N>& ext, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask)
{
  const int block {loc.block};
  const int ibase {loc.internal_base(block)};
  const std::uint64_t cur_mask_v {cur_mask ? cur_mask[perm_idx]
                                           : ~std::uint64_t {0}};
#pragma unroll
  for (int to {0}; to < N - 1; ++to) {
    const int from {perm[perm_idx * perm_size + (to + 1)]};
    loc.internal_e(i, to, ext.p[from][0]);
    loc.internal_px(i, to, ext.p[from][1]);
    loc.internal_py(i, to, ext.p[from][2]);
    loc.internal_pz(i, to, ext.p[from][3]);

    if (cur_mask && !((cur_mask_v >> to) & 1ull))
      continue;
    const Helicity hel {ext.hel[from]};
    loc.internal_helicity_at(ibase, to, hel);
    const Ptcl_num ptcl {ext.ptcl[from]};
    loc.internal_ptcl_at(ibase, to, ptcl);
    if (ptcl == GLUON) {
      loc.set_internal_c(i, to, ext.c[from]);
    }
    else {
      loc.internal_c0(i, to, ext.c[from][0]);
      loc.internal_c1(i, to, ext.c[from][1]);
      if (ext.massless[from]) {
        loc.internal_c2(i, to, C(0.0, 0.0));
        loc.internal_c3(i, to, C(0.0, 0.0));
      }
      else {
        loc.internal_c2(i, to, ext.c[from][2]);
        loc.internal_c3(i, to, ext.c[from][3]);
      }
    }
  }

  const std::uint64_t mom_mask_v {mom_mask ? mom_mask[perm_idx]
                                           : ~std::uint64_t {0}};
  for (int diag {0}, from2 {1}, to {N - 1}; diag < N - 2; ++diag) {
    for (int from1 {0}; from1 < N - 2 - diag; from1++, from2++, to++) {
      if ((mom_mask_v >> to) & 1ull) {
        loc.internal_e(i, to,
                       loc.internal_e(i, from1) + loc.internal_e(i, from2));
        loc.internal_px(i, to,
                        loc.internal_px(i, from1) + loc.internal_px(i, from2));
        loc.internal_py(i, to,
                        loc.internal_py(i, from1) + loc.internal_py(i, from2));
        loc.internal_pz(i, to,
                        loc.internal_pz(i, from1) + loc.internal_pz(i, from2));
      }
    }
    from2++;
  }
}

template <typename event_data>
inline void
reset_internal_currents_kernel(const event_data& evt, const int& i)
{
  if (evt.w(i) == 0.0)
    return;

  for (int to {evt.n_ptcl - 1}; to < evt.n_internal_states; ++to) {
    evt.internal_c0(i, to, 0.0);
    evt.internal_c1(i, to, 0.0);
    evt.internal_c2(i, to, 0.0);
    evt.internal_c3(i, to, 0.0);
  }
}
DEFINE_CUDA_KERNEL_NARGS_0(reset_internal_currents_kernel)

template <typename event_data>
inline void
reset_internal_particles_kernel(const event_data& evt, const int& b)
{
  constexpr auto _NO_PTCL = NO_PTCL;
  for (int to {evt.n_ptcl - 1}; to < evt.n_ptcl * (evt.n_ptcl - 1) / 2; ++to) {
    evt.internal_ptcl(b, to, _NO_PTCL);
  }
}
DEFINE_CUDA_KERNEL_NARGS_0(reset_internal_particles_kernel)

// Fused per-permutation kernel: copies external momenta/currents into the
// internal slots, zeroes the internal currents, and marks the internal
// particle slots as unset. This is exactly the work of prepare_momenta_kernel,
// prepare_currents_kernel, reset_internal_currents_kernel (zeroed slots
// >= n_ptcl - 1) and reset_internal_particles_kernel (over all helicity
// blocks), gathered into a single launch. The individual steps touch
// disjoint slots and keep the same per-thread evaluation order, so results
// are bitwise identical to running the four kernels back to back.
template <typename Permutations_t, typename event_data>
inline void prepare_and_reset_kernel(
    const event_data& evt, int i, int perm_idx,
    const bool& should_resolve_helicity,
    const Permutations_t& perm, const int& perm_size,
    const sm_properties& smprops)
{
  // Mirror reset_internal_particles_kernel (helicity-block kernel): zero the
  // internal particle slots for every helicity block, independent of the
  // event weight. Threads stride over blocks with the grid size.
  {
    constexpr auto _NO_PTCL = NO_PTCL;
    for (int b {i}; b < evt.n_helicity_blocks; b += evt.batch_size) {
      for (int to {evt.n_ptcl - 1}; to < evt.n_ptcl * (evt.n_ptcl - 1) / 2; ++to) {
        evt.internal_ptcl(b, to, _NO_PTCL);
      }
    }
  }

  if (evt.w(i) == 0.0)
    return;

  prepare_momenta_kernel(evt, i, perm_idx, perm, perm_size);
  prepare_currents_kernel(evt, i, perm_idx, should_resolve_helicity, perm,
                          perm_size, smprops);

  // Mirror reset_internal_currents_kernel (zeroed slots >= n_ptcl - 1).
  for (int to {evt.n_ptcl - 1}; to < evt.n_internal_states; ++to) {
    evt.internal_c0(i, to, 0.0);
    evt.internal_c1(i, to, 0.0);
    evt.internal_c2(i, to, 0.0);
    evt.internal_c3(i, to, 0.0);
  }
}
DEFINE_CUDA_KERNEL_NARGS_5(prepare_and_reset_kernel, int, perm_idx,
                           const bool&, should_resolve_helicity,
                           const Permutations_t&, perm, const int&, perm_size,
                           const sm_properties&, smprops)

template<typename event_data>
inline void evaluate_ggg_vertex_kernel(const event_data& evt, int i, int i1,
                                       int i2, int i3)
{
  CVec4 ja {evt.internal_c(i, i1)};
  CVec4 jb {evt.internal_c(i, i2)};
  Vec4 pa {evt.internal_p(i, i1)};
  Vec4 pb {evt.internal_p(i, i2)};

  constexpr auto _GLUON = GLUON;
  Vec4 pab {pa + pb};
  CVec4 jc =
      (ja * (pb + pab)) * jb + (ja * jb) * (pa - pb) - (jb * (pa + pab)) * ja;
  // Fold the overall minus sign into the accumulation (bitwise identical to
  // scaling jc by -1.0 first: negation is exact).
  evt.internal_c0(i, i3, evt.internal_c0(i, i3) - jc[0]);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) - jc[1]);
  evt.internal_c2(i, i3, evt.internal_c2(i, i3) - jc[2]);
  evt.internal_c3(i, i3, evt.internal_c3(i, i3) - jc[3]);

  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  evt.internal_helicity_at(ibase, i3, Helicity::unset);
  evt.internal_ptcl_at(ibase, i3, _GLUON);
}

template <typename event_data>
inline void
evaluate_massless_fermion_vector_vertex_kernel(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                Ptcl_num p, C coupling,
                                                Ptcl_num p_out)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h {evt.internal_helicity_at(ibase, i1)};

  // Obtain fermion spinor s and vector-boson 4-vector j.
  // Shared implementation of the massless fermion-vector vertex (Eq. (55)+(57)
  // of arXiv:0808.3674v1); previously duplicated verbatim as
  // evaluate_fvf_vertex_kernel and evaluate_massless_qgq_vertex_kernel.
  const C s0 {evt.internal_c0(i, i1)};
  const C s1 {evt.internal_c1(i, i1)};
  CVec4 j {evt.internal_c(i, i2)};

  const C j_plus {j.p_plus()};
  const C j_minus {j.p_minus()};
  const C j_perp {j[1] + C(0,1) * j[2]};
  const C j_perp_star {j[1] - C(0,1) * j[2]};
  C upper, lower;
  if (p > 0) {
    // ubar-j vertex
    if (h == Helicity::plus) {
      upper = s0 * j_minus - s1 * j_perp;
      lower = -s0 * j_perp_star + s1 * j_plus;
    }
    else {
      upper = s0 * j_plus + s1 * j_perp;
      lower = s0 * j_perp_star + s1 * j_minus;
    }
  }
  else {
    // j-v vertex
    if (h == Helicity::plus) {
      upper = s0 * j_plus + s1 * j_perp_star;
      lower = s0 * j_perp + s1 * j_minus;
    }
    else {
      upper = s0 * j_minus - s1 * j_perp_star;
      lower = -s0 * j_perp + s1 * j_plus;
    }
  }

  upper *= coupling;
  lower *= coupling;
  evt.internal_c0(i, i3, evt.internal_c0(i, i3) + upper);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) + lower);

  evt.internal_helicity_at(ibase, i3, h);
  evt.internal_ptcl_at(ibase, i3, p_out);
}

template <typename event_data>
inline void
evaluate_massless_fermion_vector_vertex_kernel(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                Ptcl_num p, C coupling)
{
   evaluate_massless_fermion_vector_vertex_kernel(evt, i, i1, i2, i3, p,
                                                  coupling, p);
}

template<typename event_data>
inline void evaluate_massive_qgq_vertex_kernel(const event_data& evt, int i,
                                               int i1, int i2, int i3,
                                               Ptcl_num p, C coupling)
{
  // Obtain quark spinor s and gluon 4-vector j
  CVec4 s {evt.internal_c(i, i1)};
  CVec4 j {evt.internal_c(i, i2)};

  // Calculate Eq. (55)+(57) of arXiv:0808.3674v1
  const C j_plus {j.p_plus()};
  const C j_minus {j.p_minus()};
  const C j_perp {j[1] + C(0,1) * j[2]};
  const C j_perp_star {j[1] - C(0,1) * j[2]};
  CVec4 s_new;
  if (p > 0) {
    s_new[0] = s[2] * j_plus + s[3] * j_perp;
    s_new[1] = s[2] * j_perp_star + s[3] * j_minus;
    s_new[2] = s[0] * j_minus - s[1] * j_perp;
    s_new[3] = -s[0] * j_perp_star + s[1] * j_plus;
  }
  else {
    s_new[0] = s[2] * j_minus - s[3] * j_perp_star;
    s_new[1] = -s[2] * j_perp + s[3] * j_plus;
    s_new[2] = s[0] * j_plus + s[1] * j_perp_star;
    s_new[3] = s[0] * j_perp + s[1] * j_minus;
  }
  s_new *= coupling;
  evt.internal_c0(i, i3, evt.internal_c0(i, i3) + s_new[0]);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) + s_new[1]);
  evt.internal_c2(i, i3, evt.internal_c2(i, i3) + s_new[2]);
  evt.internal_c3(i, i3, evt.internal_c3(i, i3) + s_new[3]);

  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  evt.internal_helicity_at(ibase, i3, Helicity::unset);
  evt.internal_ptcl_at(ibase, i3, p);
}

template <typename event_data>
inline void evaluate_ffv_vertex_kernel(const event_data& evt,
                                                       int i, int i1, int i2,
                                                       int i3, C coupling)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h1 {evt.internal_helicity_at(ibase, i1)};

  const C u0 {evt.internal_c0(i, i1)};
  const C u1 {evt.internal_c1(i, i1)};
  const C v0 {evt.internal_c0(i, i2)};
  const C v1 {evt.internal_c1(i, i2)};

  // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
  const C u0v0 {u0 * v0};
  const C u1v1 {u1 * v1};
  const C u0v1 {u0 * v1};
  const C u1v0 {u1 * v0};
  CVec4 j;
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

  j *= coupling;

  evt.internal_c0(i, i3, evt.internal_c0(i, i3) + j[0]);
  evt.internal_c1(i, i3, evt.internal_c1(i, i3) + j[1]);
  evt.internal_c2(i, i3, evt.internal_c2(i, i3) + j[2]);
  evt.internal_c3(i, i3, evt.internal_c3(i, i3) + j[3]);

  evt.internal_helicity_at(ibase, i3, Helicity::unset);
}

template<typename event_data>
inline void evaluate_massless_ffv_vertex_kernel(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                Ptcl_num p3)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h1 {evt.internal_helicity_at(ibase, i1)};

  const C u0 {evt.internal_c0(i, i1)};
  const C u1 {evt.internal_c1(i, i1)};
  const C v0 {evt.internal_c0(i, i2)};
  const C v1 {evt.internal_c1(i, i2)};

  // Calculate Eq. (56)+(58) of arXiv:0808.3674v1
  const C u0v0 {u0 * v0};
  const C u1v1 {u1 * v1};
  const C u0v1 {u0 * v1};
  const C u1v0 {u1 * v0};
  CVec4 j;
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

  evt.internal_helicity_at(ibase, i3, Helicity::unset);
  evt.internal_ptcl_at(ibase, i3, p3);
}

template<typename event_data>
inline void evaluate_massive_ffv_vertex_kernel(const event_data& evt, int i,
                                               int i1, int i2, int i3, Ptcl_num p3)
{
  const CVec4 u {evt.internal_c(i, i1)};
  const CVec4 v {evt.internal_c(i, i2)};

  // Cf. Sherpa/METOOLS/Vertices/FFV_LC.C
  const C u3v1 {u[3] * v[1]};
  const C u2v0 {u[2] * v[0]};
  const C u2v1 {-u[2] * v[1]};
  const C u3v0 {-u[3] * v[0]};

  const C u0v2 {u[0] * v[2]};
  const C u1v3 {u[1] * v[3]};
  const C u0v3 {u[0] * v[3]};
  const C u1v2 {u[1] * v[2]};

  CVec4 j;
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
  const int ibase {evt.internal_base(block)};
  evt.internal_helicity_at(ibase, i3, Helicity::unset);
  evt.internal_ptcl_at(ibase, i3, p3);
}

template<typename event_data>
inline void evaluate_gggg_vertex_kernel(const event_data& evt, int i, int i1,
                                        int i2, int i3, int i4)
{
  CVec4 ja {evt.internal_c(i, i1)};
  CVec4 jb {evt.internal_c(i, i2)};
  CVec4 jc {evt.internal_c(i, i3)};

  CVec4 j {2.0 * (ja * jc) * jb - (ja * jb) * jc - (jc * jb) * ja};

  // NOTE: No additional coupling factor present.

  evt.internal_c0(i, i4, evt.internal_c0(i, i4) + j[0]);
  evt.internal_c1(i, i4, evt.internal_c1(i, i4) + j[1]);
  evt.internal_c2(i, i4, evt.internal_c2(i, i4) + j[2]);
  evt.internal_c3(i, i4, evt.internal_c3(i, i4) + j[3]);

  constexpr auto _GLUON = GLUON;
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  evt.internal_helicity_at(ibase, i4, Helicity::unset);
  evt.internal_ptcl_at(ibase, i4, _GLUON);
}

template<typename event_data>
inline void evaluate_massless_boson_propagator_kernel(const event_data& evt,
                                                                      int i, int i1,
                                                                      int i1prime
)
{  // Evaluate propagator of the i'th event, for the i1'th internal momentum, and
  // multiply the result to the i1prime'th internal current. Usually, i1 =
  // i1prime, but we use i1 != i1prime for the simultaneous evaluation of the
  // Z/boson propagator, where i1prime is the auxiliary photon current index.
  Vec4 mom {evt.internal_p(i, i1)};
  double prop {1.0 / mom.abs2()};
  evt.internal_c0(i, i1prime, evt.internal_c0(i, i1prime) * prop);
  evt.internal_c1(i, i1prime, evt.internal_c1(i, i1prime) * prop);
  evt.internal_c2(i, i1prime, evt.internal_c2(i, i1prime) * prop);
  evt.internal_c3(i, i1prime, evt.internal_c3(i, i1prime) * prop);
}

template<typename event_data>
inline void evaluate_massless_boson_propagator_kernel(const event_data& evt,
                                                                      int i, int i1)
{
  evaluate_massless_boson_propagator_kernel(evt, i, i1, i1);
}


template<typename event_data>
inline void evaluate_massive_boson_propagator_kernel(const event_data& evt,
                                                     int i, int i1,
                                                     C complex_mass2)
{
  const Vec4 mom {evt.internal_p(i, i1)};
  const C prop {1.0 / (mom.abs2() - complex_mass2)};
  evt.internal_c0(i, i1, evt.internal_c0(i, i1) * prop);
  evt.internal_c1(i, i1, evt.internal_c1(i, i1) * prop);
  evt.internal_c2(i, i1, evt.internal_c2(i, i1) * prop);
  evt.internal_c3(i, i1, evt.internal_c3(i, i1) * prop);
}

template<typename event_data>
inline void evaluate_massless_quark_propagator_kernel(const event_data& evt,
                                                      int i, int i1, Ptcl_num p)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h {evt.internal_helicity_at(ibase, i1)};

  const Vec4 mom {evt.internal_p(i, i1)};
  const C prefac {C(0,1) / mom.abs2()};
  const double p_plus {mom.p_plus()};
  const double p_minus {mom.p_minus()};
  const C p_perp {mom[1] + C(0,1) * mom[2]};
  const C p_perp_star {Complex::conj(p_perp)};
  const C s0 {evt.internal_c0(i, i1)};
  const C s1 {evt.internal_c1(i, i1)};
  C upper, lower;
  if (p > 0) {
    // ubar * pslash
    if (h == Helicity::plus) {
      upper = s0 * p_plus + s1 * p_perp;
      lower = s0 * p_perp_star + s1 * p_minus;
    }
    else {
      upper = s0 * p_minus - s1 * p_perp;
      lower = -s0 * p_perp_star + s1 * p_plus;
    }
  }
  else {
    // (-pslash) * v
    if (h == Helicity::plus) {
      upper = -s0 * p_minus + s1 * p_perp_star;
      lower = s0 * p_perp - s1 * p_plus;
    }
    else {
      upper = -s0 * p_plus - s1 * p_perp_star;
      lower = -s0 * p_perp - s1 * p_minus;
    }
  }
  evt.internal_c0(i, i1,prefac * upper);
  evt.internal_c1(i, i1,prefac * lower);
  evt.internal_c2(i, i1,0.0);
  evt.internal_c3(i, i1,0.0);
}

template<typename event_data>
inline void evaluate_massive_quark_propagator_kernel(const event_data& evt,
                                                     int i, int i1, Ptcl_num p,
                                                     C complex_mass2)
{
  const C complex_mass {Complex::sqrt(complex_mass2)};

  const Vec4 mom {evt.internal_p(i, i1)};
  const C prefac {C(0,1) / (mom.abs2() - complex_mass2)};
  const double p_plus {mom.p_plus()};
  const double p_minus {mom.p_minus()};
  const C p_perp {mom[1] + C(0,1) * mom[2]};
  const C p_perp_star {Complex::conj(p_perp)};
  CVec4 s {evt.internal_c(i, i1)};
  CVec4 j;
  if (p > 0) {
    j[0] = s[2] * p_plus + s[3] * p_perp;
    j[1] = s[2] * p_perp_star + s[3] * p_minus;
    j[2] = s[0] * p_minus - s[1] * p_perp;
    j[3] = -s[0] * p_perp_star + s[1] * p_plus;
  }
  else {
    j[0] = -s[2] * p_minus + s[3] * p_perp_star;
    j[1] = s[2] * p_perp - s[3] * p_plus;
    j[2] = -s[0] * p_plus - s[1] * p_perp_star;
    j[3] = -s[0] * p_perp - s[1] * p_minus;
  }
  evt.set_internal_c(i, i1, (j + complex_mass * s) * prefac);
}

template<typename event_data>
inline void update_matrix_element_kernel(const event_data& evt, int i,
                                         int qcd_perm_idx, double perm_sign,
                                         int final_idx, Ptcl_num pb,
                                         bool should_resolve_helicity,
                                         const sm_properties& smprops,
                                         bool first_qed = false)
{
  if (evt.w(i) == 0.0)
    return;

  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity final_h {evt.helicity(block, final_idx)};
  Helicity h_for_access {final_h};
  if (!should_resolve_helicity) {
    // To access currents with sampled helicities, we need to use unset.
    h_for_access = Helicity::unset;
  }

  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};

  const CVec4 ja {evt.internal_c(i, last_idx)};
  const CVec4 jb {evt.c(i, final_idx, h_for_access)};
  C me {0.0};
  if (pb != GLUON) {
    if (smprops.mass(pb) == 0.0) {
      if (final_h != last_h)
        me = ja[0] * jb[0] + ja[1] * jb[1];
    }
    else {
      me = ja[0] * jb[0] + ja[1] * jb[1] + ja[2] * jb[2] + ja[3] * jb[3];
    }
  }
  else {
    me = ja * jb;
  }
  if (first_qed) {
    // First QED permutation for this QCD slot in this colour sum: overwrite
    // instead of accumulating onto zero-initialised memory (bitwise identical
    // to 0.0 + x, except -0.0 vs +0.0 which compares equal).
    evt.me_real(i, qcd_perm_idx) = perm_sign * me.real() + 0.0;
    evt.me_imag(i, qcd_perm_idx) = perm_sign * me.imag() + 0.0;
  } else {
    evt.me_real(i, qcd_perm_idx) = evt.me_real(i, qcd_perm_idx) + perm_sign * me.real();
    evt.me_imag(i, qcd_perm_idx) = evt.me_imag(i, qcd_perm_idx) + perm_sign * me.imag();
  }
}
DEFINE_CUDA_KERNEL_NARGS_5(update_matrix_element_kernel, int, qcd_perm_idx,
                           double, perm_sign, int, final_idx, Ptcl_num, pb,
                           bool, should_resolve_helicity)

template<typename event_data>
inline void update_matrix_element_with_cached_summing_kernel(
    const event_data& evt, int i, int qcd_perm_idx, double perm_sign,
    int final_idx, Ptcl_num pb,
    const sm_properties& smprops, bool first_qed = false)
{
  if (evt.w(i) == 0.0)
    return;

  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};

  const CVec4 ja {evt.internal_c(i, last_idx)};
  const CVec4 jb_minus {evt.c(i, final_idx, Helicity::minus)};
  const CVec4 jb_plus {evt.c(i, final_idx, Helicity::plus)};
  C me_minus {0.0, 0.0};
  C me_plus {0.0, 0.0};
  if (pb != GLUON) {
    if (smprops.mass(pb) == 0.0) {
      if (Helicity::minus != last_h) {
        me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1];
      }
      else {
        me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1];
      }
    }
    else {
      me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1] +
                ja[2] * jb_plus[2] + ja[3] * jb_plus[3];
      me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1] +
                 ja[2] * jb_minus[2] + ja[3] * jb_minus[3];
    }
  }
  else {
    me_plus = ja * jb_plus;
    me_minus = ja * jb_minus;
  }
  if (first_qed) {
    evt.me_real(i, qcd_perm_idx) = perm_sign * me_plus.real() + 0.0;
    evt.me_imag(i, qcd_perm_idx) = perm_sign * me_plus.imag() + 0.0;
    evt.alt_me_real(i, qcd_perm_idx, perm_sign * me_minus.real() + 0.0);
    evt.alt_me_imag(i, qcd_perm_idx, perm_sign * me_minus.imag() + 0.0);
  } else {
    evt.me_real(i, qcd_perm_idx) = (evt.me_real(i, qcd_perm_idx) + perm_sign * me_plus.real());
    evt.me_imag(i, qcd_perm_idx) = (evt.me_imag(i, qcd_perm_idx) + perm_sign * me_plus.imag());
    evt.alt_me_real(i, qcd_perm_idx, evt.alt_me_real(i, qcd_perm_idx) + perm_sign * me_minus.real());
    evt.alt_me_imag(i, qcd_perm_idx, evt.alt_me_imag(i, qcd_perm_idx) + perm_sign * me_minus.imag());
  }
}
DEFINE_CUDA_KERNEL_NARGS_5(update_matrix_element_with_cached_summing_kernel,
                           int, qcd_perm_idx, double, perm_sign, int, final_idx,
                           Ptcl_num, pb, const sm_properties&, smprops)

// Register-accumulating variants of the two update kernels above. Used inside
// the fused QED-group kernel: instead of a global read-modify-write of the
// me_real/me_imag/(alt) slots for every QED permutation, permutations accumulate
// into local doubles and the slots are stored once at the end of the group.
// The summation order (left-to-right over the group) is unchanged, so results
// are bitwise identical to the store-per-permutation version.
template<typename event_data>
inline void accumulate_matrix_element(
    const event_data& evt, int i, double perm_sign,
    int final_idx, Ptcl_num pb,
    bool should_resolve_helicity,
    const sm_properties& smprops,
    double& acc_re, double& acc_im)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity final_h {evt.helicity(block, final_idx)};
  Helicity h_for_access {final_h};
  if (!should_resolve_helicity) {
    h_for_access = Helicity::unset;
  }

  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};

  const CVec4 ja {evt.internal_c(i, last_idx)};
  const CVec4 jb {evt.c(i, final_idx, h_for_access)};
  C me {0.0};
  if (pb != GLUON) {
    if (smprops.mass(pb) == 0.0) {
      if (final_h != last_h)
        me = ja[0] * jb[0] + ja[1] * jb[1];
    }
    else {
      me = ja[0] * jb[0] + ja[1] * jb[1] + ja[2] * jb[2] + ja[3] * jb[3];
    }
  }
  else {
    me = ja * jb;
  }
  acc_re = acc_re + perm_sign * me.real();
  acc_im = acc_im + perm_sign * me.imag();
}

template<typename event_data>
inline void accumulate_matrix_element_cached(
    const event_data& evt, int i, double perm_sign,
    int final_idx, Ptcl_num pb,
    const sm_properties& smprops,
    double& acc_re, double& acc_im, double& acc_alt_re, double& acc_alt_im)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  C me_minus {0.0, 0.0};
  C me_plus {0.0, 0.0};
  if (pb != GLUON) {
    const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};
    if (smprops.mass(pb) == 0.0) {
      // A massless fermion current has only two non-zero components, and the
      // helicity gate selects exactly one of the two external helicities.
      // Load just those two complex components instead of two full CVec4s.
      const C ja0 {evt.internal_c0(i, last_idx)};
      const C ja1 {evt.internal_c1(i, last_idx)};
      if (Helicity::minus != last_h) {
        me_minus = ja0 * evt.c0(i, final_idx, Helicity::minus)
                 + ja1 * evt.c1(i, final_idx, Helicity::minus);
      }
      else {
        me_plus = ja0 * evt.c0(i, final_idx, Helicity::plus)
                + ja1 * evt.c1(i, final_idx, Helicity::plus);
      }
    }
    else {
      const CVec4 ja {evt.internal_c(i, last_idx)};
      const CVec4 jb_minus {evt.c(i, final_idx, Helicity::minus)};
      const CVec4 jb_plus {evt.c(i, final_idx, Helicity::plus)};
      me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1] +
                ja[2] * jb_plus[2] + ja[3] * jb_plus[3];
      me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1] +
                 ja[2] * jb_minus[2] + ja[3] * jb_minus[3];
    }
  }
  else {
    const CVec4 ja {evt.internal_c(i, last_idx)};
    const CVec4 jb_minus {evt.c(i, final_idx, Helicity::minus)};
    const CVec4 jb_plus {evt.c(i, final_idx, Helicity::plus)};
    me_plus = ja * jb_plus;
    me_minus = ja * jb_minus;
  }
  acc_re = acc_re + perm_sign * me_plus.real();
  acc_im = acc_im + perm_sign * me_plus.imag();
  acc_alt_re = acc_alt_re + perm_sign * me_minus.real();
  acc_alt_im = acc_alt_im + perm_sign * me_minus.imag();
}

// Cached-summing accumulation using the external state already cached in
// registers by load_local_external_state().  In summed-helicity mode
// ext.c[final_idx] holds the current for ext.hel[final_idx], so at most the
// opposite helicity has to be fetched from global memory.  For a massless
// final fermion the helicity gate needs only one helicity and only c0/c1.
// All arithmetic and accumulation ordering is identical to
// accumulate_matrix_element_cached().
template <int N, typename event_data>
inline void accumulate_matrix_element_cached_from_external(
    const event_data& evt, int i, double perm_sign,
    int final_idx, Ptcl_num pb, const Local_external_state<N>& ext,
    const sm_properties& smprops,
    double& acc_re, double& acc_im, double& acc_alt_re, double& acc_alt_im)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const int last_idx {evt.n_ptcl * (evt.n_ptcl - 1) / 2 - 1};
  C me_minus {0.0, 0.0};
  C me_plus {0.0, 0.0};
  if (pb != GLUON) {
    const Helicity last_h {evt.internal_helicity_at(ibase, last_idx)};
    if (smprops.mass(pb) == 0.0) {
      const C ja0 {evt.internal_c0(i, last_idx)};
      const C ja1 {evt.internal_c1(i, last_idx)};
      if (Helicity::minus != last_h) {
        if (ext.hel[final_idx] == Helicity::minus) {
          me_minus = ja0 * ext.c[final_idx][0]
                   + ja1 * ext.c[final_idx][1];
        }
        else {
          me_minus = ja0 * evt.c0(i, final_idx, Helicity::minus)
                   + ja1 * evt.c1(i, final_idx, Helicity::minus);
        }
      }
      else {
        if (ext.hel[final_idx] == Helicity::plus) {
          me_plus = ja0 * ext.c[final_idx][0]
                  + ja1 * ext.c[final_idx][1];
        }
        else {
          me_plus = ja0 * evt.c0(i, final_idx, Helicity::plus)
                  + ja1 * evt.c1(i, final_idx, Helicity::plus);
        }
      }
    }
    else {
      const CVec4 ja {evt.internal_c(i, last_idx)};
      CVec4 jb_minus {ext.c[final_idx]};
      CVec4 jb_plus {ext.c[final_idx]};
      if (ext.hel[final_idx] != Helicity::minus)
        jb_minus = evt.c(i, final_idx, Helicity::minus);
      if (ext.hel[final_idx] != Helicity::plus)
        jb_plus = evt.c(i, final_idx, Helicity::plus);
      me_plus = ja[0] * jb_plus[0] + ja[1] * jb_plus[1] +
                ja[2] * jb_plus[2] + ja[3] * jb_plus[3];
      me_minus = ja[0] * jb_minus[0] + ja[1] * jb_minus[1] +
                 ja[2] * jb_minus[2] + ja[3] * jb_minus[3];
    }
  }
  else {
    const CVec4 ja {evt.internal_c(i, last_idx)};
    CVec4 jb_minus {ext.c[final_idx]};
    CVec4 jb_plus {ext.c[final_idx]};
    if (ext.hel[final_idx] != Helicity::minus)
      jb_minus = evt.c(i, final_idx, Helicity::minus);
    if (ext.hel[final_idx] != Helicity::plus)
      jb_plus = evt.c(i, final_idx, Helicity::plus);
    me_plus = ja * jb_plus;
    me_minus = ja * jb_minus;
  }
  acc_re = acc_re + perm_sign * me_plus.real();
  acc_im = acc_im + perm_sign * me_plus.imag();
  acc_alt_re = acc_alt_re + perm_sign * me_minus.real();
  acc_alt_im = acc_alt_im + perm_sign * me_minus.imag();
}

template<typename event_data>
inline void evaluate_fzf_vertex(const event_data& evt, int i,
                                              int i1, int i2, int i3,
                                              Ptcl_num p,
                                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity hel {evt.internal_helicity_at(ibase, i1)};
  const double p_charge {smprops.charge(std::abs(p))};
  C coupling;
  if ((p > 0) ^ (hel == Helicity::minus)) {
    // right-handed current
    coupling = -C(0,1) * p_charge * smprops.stripped_g_right();
  }
  else {
    // left-handed current
    const double weak_isospin {p_charge < 0 ? -0.5 : 0.5};
    coupling = C(0, 1) * (p_charge * smprops.stripped_g_left_1() +
                          weak_isospin * smprops.stripped_g_left_2());
  }
  evaluate_massless_fermion_vector_vertex_kernel(evt, i, i1, i2, i3, p, coupling);
}

template<typename event_data>
inline void evaluate_fwf_vertex(const event_data& evt, int i,
                                              int i1, int i2, int i3,
                                              Ptcl_num p,
                                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity hel {evt.internal_helicity_at(ibase, i1)};
  if ((p > 0) ^ (hel == Helicity::minus)) {
    // right-handed current
    return;
  }
  // left-handed current
  const C coupling {C(0, 1) * smprops.stripped_g_wff()};

  // Write su2_partner(p) directly in a single store; avoids the transient
  // wrong-flavour write (p -> su2_partner(p)) that races across work-groups
  // whenever internal_ptcl is shared.
  evaluate_massless_fermion_vector_vertex_kernel(evt, i, i1, i2, i3, p,
                                                 coupling, su2_partner(p));
}

template<typename event_data>
inline void evaluate_fvf_vertex(const event_data& evt, int i, int i1, int i2,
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
    // TODO: Extend to massive fermions. This is trivial for the photon vertex,
    // but we are missing an implementation for the Z-boson vertex.
    // The same is true for the W-boson vertex.

    // First treat the Z, as usual.
    evaluate_fzf_vertex(evt, i, i1, i2, i3, p1, smprops);

    // Now treat the photon, where i2prime is used instead of i2. At i2prime we
    // stored the ffv * propagator current of the photon in evaluate_ffv_vertex.
    // Note that the same i3 is used as for the Z, i.e. the result is added to
    // the same outgoing index.
    const int i2prime {evt.auxiliary_photon_current_idx()};
    coupling *= smprops.charge(std::abs(p1));
    evaluate_massless_fermion_vector_vertex_kernel(evt, i, i1, i2prime, i3, p1, coupling);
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
      evaluate_massless_fermion_vector_vertex_kernel(evt, i, i1, i2, i3, p1, coupling);
    }
    else {
      evaluate_massive_qgq_vertex_kernel(evt, i, i1, i2, i3, p1, coupling);
  }
  }
}

template <typename event_data>
inline void evaluate_ffz_vertex(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                double charge,
                                                double weak_isospin,
                                                const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
  const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
  if (h1 == h2) {
    return;
  }

  C coupling;
  if (h1 == Helicity::plus) {
    // right-handed current
    coupling = 1.0 * charge * smprops.stripped_g_right();
  }
  else {
    // left-handed current
    coupling = -1.0 * (charge * smprops.stripped_g_left_1() +
                       weak_isospin * smprops.stripped_g_left_2());
  }

  evaluate_ffv_vertex_kernel(evt, i, i1, i2, i3, coupling);
}

template <typename event_data>
inline void evaluate_ffw_vertex(const event_data& evt, int i,
                                                int i1, int i2, int i3,
                                                const sm_properties& smprops)
{ 
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
  const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
  if (h1 == h2 || h1 == Helicity::plus) {
    return;
  }

  const double charge {1};
  C coupling {-1.0 * charge * smprops.stripped_g_wff()};
  evaluate_ffv_vertex_kernel(evt, i, i1, i2, i3, coupling);
}

template<typename event_data>
inline void evaluate_massless_ffv_vertex(const event_data& evt,
                                                       int i, int i1, int i2,
                                                       int i3, Ptcl_num p3)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
  const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
  if (h1 == h2) {
    return;
  }
  evaluate_massless_ffv_vertex_kernel(evt, i, i1, i2, i3, p3);
}

template <typename event_data>
inline void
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
  else
    p3 = active_neutral_gauge_boson;

  if (p3 == d_PHOTON_AND_Z) {
    // We use the standard i3 current to evaluate the Z vertex; the Z propagator
    // will be added as usual after calculating all vertices.
    const int block {i / HELICITY_BLOCK_SIZE};
    const int ibase {evt.internal_base(block)};
    const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
    const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
    if (h1 != h2) {
      evaluate_ffz_vertex(evt, i, i1, i2, i3, -1.0, -0.5, smprops);
      evt.internal_ptcl_at(ibase, i3, d_PHOTON_AND_Z);

      // We use the auxiliary i3prime current to evaluate the photon vertex; as
      // this auxiliary storage is outside the normal recursion, we have to add
      // the propagator manually, we do it here immediately after the vertex
      // evaluation; the auxiliary i3prime current will be added to the Z current
      // (stored in i3) when the recursion reaches the corresponding fvf vertex.
      const int i3prime {evt.auxiliary_photon_current_idx()};
      evaluate_massless_ffv_vertex(evt, i, i1, i2, i3prime, PHOTON);
      evaluate_massless_boson_propagator_kernel(evt, i, i3, i3prime);
    } else {
      evt.internal_ptcl_at(ibase, i3, d_NO_PTCL);
    }
  }
  else if (p3 == d_Z) {
    const int block {i / HELICITY_BLOCK_SIZE};
    const int ibase {evt.internal_base(block)};
    const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
    const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
    if (h1 != h2) {
      if (is_neutrino(p1)) {
        evaluate_ffz_vertex(evt, i, i1, i2, i3, 0.0, 0.5, smprops);
      }
      else {
        evaluate_ffz_vertex(evt, i, i1, i2, i3, -1.0, -0.5, smprops);
      }
      evt.internal_ptcl_at(ibase, i3, d_Z);
    }
  }
  else if (p3 == d_W) {
    const int block {i / HELICITY_BLOCK_SIZE};
    const int ibase {evt.internal_base(block)};
    const Helicity h1 {evt.internal_helicity_at(ibase, i1)};
    const Helicity h2 {evt.internal_helicity_at(ibase, i2)};
    if (h1 != h2 && h1 != Helicity::plus) {
      evaluate_ffw_vertex(evt, i, i1, i2, i3, smprops);
      const double charge {smprops.charge(p1) + smprops.charge(p2)};
      evt.internal_ptcl_at(ibase, i3, (charge > 0.0) ? d_W : -d_W);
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
inline void evaluate_3_vertex(const event_data& evt, int i, int i1, int i2,
                              int i3, const Ptcl_num active_neutral_gauge_boson,
                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  Ptcl_num p1 {evt.internal_ptcl_at(ibase, i1)};
  Ptcl_num p2 {evt.internal_ptcl_at(ibase, i2)};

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
inline void evaluate_4_vertex(const event_data& evt, int i,
                                            int i1, int i2, int i3, int i4)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  const Ptcl_num p1 {evt.internal_ptcl_at(ibase, i1)};
  const Ptcl_num p2 {evt.internal_ptcl_at(ibase, i2)};
  const Ptcl_num p3 {evt.internal_ptcl_at(ibase, i3)};

  if (p1 == GLUON && p2 == GLUON && p3 == GLUON) {
    // Gluon-gluon-gluon vertex
    evaluate_gggg_vertex_kernel(evt, i, i1, i2, i3, i4);
  }
}

template<typename event_data>
inline void evaluate_propagator(const event_data& evt, int i,
                                              int i1,
                                              const sm_properties& smprops)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  Ptcl_num p {evt.internal_ptcl_at(ibase, i1)};
  if (p == PHOTON_AND_Z)
    // For the photon/Z case, the photon ffv * propagator term is already
    // evaluated together in evaluate_ffv_vertex and written to an auxiliary
    // current. Hence, we only need to care about the Z part here.
    p = Z;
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
inline void perform_kernel(const event_data& evt, const int& i,
                           const Ptcl_num& active_neutral_gauge_boson,
                           const sm_properties& smprops)
{
  if (evt.w(i) == 0.0)
    return;

  const int block {i / HELICITY_BLOCK_SIZE};
  const int ibase {evt.internal_base(block)};
  // Iterate diagonals of the current matrix.
  for (int m {1}; m < evt.n_ptcl; m++) {

    // Iterate entries on the mth diagonal.
    for (int k {0}; k < evt.n_ptcl - m - 1; k++) {

      const int current {index(k, k + m, evt.n_ptcl)};

      // Iterate possible three vertices.
      for (int i1 {k}; i1 < k + m; i1++) {
        const int idx1 {index(k, i1, evt.n_ptcl)};
        evaluate_3_vertex(evt, i, idx1, index(i1 + 1, k + m, evt.n_ptcl),
                          current, active_neutral_gauge_boson, smprops);

        // Iterate possible four vertices. The four-gluon vertex requires idx1
        // to be a gluon; skip the inner loop otherwise (bitwise identical).
        if (evt.internal_ptcl_at(ibase, idx1) != GLUON)
          continue;
        for (int i2 {i1 + 1}; i2 < k + m; i2++) {
          evaluate_4_vertex(evt, i, idx1, index(i1 + 1, i2, evt.n_ptcl),
                            index(i2 + 1, k + m, evt.n_ptcl), current);
        }
      }
      if (evt.internal_ptcl_at(ibase, current) == NO_PTCL)
        continue;
      if (m < evt.n_ptcl - 2)
        evaluate_propagator(evt, i, current, smprops);
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_2(perform_kernel, Ptcl_num, active_neutral_gauge_boson,
                           const sm_properties&, smprops)

// ---------------------------------------------------------------------------
// Precomputed static plan execution (see recursion_plan.h/.cpp).
// Applies a propagator for the given (already resolved) particle type.
// Clamp a helicity-block index to the device-side hel_conf_idx allocation
// (1 for non-sampled treatments, n_helicity_blocks for sampled).
inline int plan_clamp_block(const int block, const int n_helicity_blocks)
{
  return block < n_helicity_blocks ? block : (n_helicity_blocks - 1);
}

template <typename event_data>
inline void apply_propagator_plan_kernel(const event_data& evt,
                                                         const int i,
                                                         const int i1,
                                                         const Ptcl_num p_in,
                                                         const double cm2_re,
                                                         const double cm2_im)
{
  Ptcl_num p {p_in};
  if (cm2_re == 0.0 && cm2_im == 0.0) {
    if (is_boson(p)) {
      evaluate_massless_boson_propagator_kernel(evt, i, i1);
    }
    else {
      evaluate_massless_quark_propagator_kernel(evt, i, i1, p);
    }
  }
  else {
    const C complex_mass2 {cm2_re, cm2_im};
    if (is_boson(p)) {
      evaluate_massive_boson_propagator_kernel(evt, i, i1, complex_mass2);
    }
    else {
      evaluate_massive_quark_propagator_kernel(evt, i, i1, p, complex_mass2);
    }
  }
}

template <typename event_data>
inline void plan_apply_state(const event_data& evt,
                                             const int base,
                                             const int slot,
                                             const std::int32_t g,
                                             const std::int32_t h)
{
  if (g != PLAN_SKIP)
    evt.internal_helicity_at(base, slot, static_cast<Helicity>(g));
  if (h != PLAN_SKIP)
    evt.internal_ptcl_at(base, slot, static_cast<Ptcl_num>(h));
}

template <typename event_data>
inline void execute_recursion_plan(const event_data& evt,
                                   const int i,
                                   const int block,
                                   const Plan_op_packed* ops,
                                   const int n_ops,
                                   const Plan_constant* constants,
                                   const sm_properties& smprops)
{
  (void) smprops; // all couplings/masses are baked into the ops at plan build time
  const int base {evt.internal_base(block)};
  for (int t = 0; t < n_ops; ++t) {
    const std::uint64_t w {ops[t].word};
    switch (static_cast<Plan_op_code>(plan_unpack_code(w))) {
    case PLAN_OP_GGG:
      evaluate_ggg_vertex_kernel(evt, i, plan_unpack_a(w), plan_unpack_b(w),
                                 plan_unpack_c(w));
      // plan_apply_state elided: kernel already stores hel=unset, ptcl=GLUON (identical values)
      break;
    case PLAN_OP_GGGG:
      evaluate_gggg_vertex_kernel(evt, i, plan_unpack_a(w), plan_unpack_b(w),
                                  plan_unpack_c(w), plan_unpack_d(w));
      // plan_apply_state elided: kernel already stores hel=unset, ptcl=GLUON (identical values)
      break;
    case PLAN_OP_QGQ_MASSLESS: {
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_massless_fermion_vector_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)), C(0.0, k.e));
      // plan_apply_state elided: kernel already stores hel(i1), ptcl=p
      break;
    }
    case PLAN_OP_QGQ_MASSIVE: {
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_massive_qgq_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)), C(0.0, k.e));
      // plan_apply_state elided: kernel already stores hel=unset, ptcl=p
      break;
    }
    case PLAN_OP_FFZ: {
      // Coupling baked into the plan's constant table (coupling = C(e, f)).
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_ffv_vertex_kernel(evt, i, plan_unpack_a(w), plan_unpack_b(w),
                                 plan_unpack_c(w), C(k.e, k.f));
      // evaluate_ffv_vertex_kernel already stores hel=unset; ptcl stored here.
      plan_apply_state(evt, base, plan_unpack_c(w), PLAN_SKIP,
                       plan_unpack_h(w));
      break;
    }
    case PLAN_OP_FWF: {
      // Coupling baked into the op; live only (veto resolved at plan time).
      // Pass su2_partner(p) (= plan_unpack_h(w)) directly as p_out to avoid
      // the transient double-write to internal_ptcl.
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_massless_fermion_vector_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)), C(k.e, k.f),
          static_cast<Ptcl_num>(plan_unpack_h(w)));
      break;
    }
    case PLAN_OP_FZF: {
      // Coupling baked into the op; hel=h1 and ptcl are stored by the fvf kernel.
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_massless_fermion_vector_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)), C(k.e, k.f));
      // plan_apply_state elided: kernel stores hel=h1, ptcl=p (as the reference).
      break;
    }
    case PLAN_OP_FFW: {
      // Coupling baked into the op; veto resolved at plan time.
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      evaluate_ffv_vertex_kernel(evt, i, plan_unpack_a(w), plan_unpack_b(w),
                                 plan_unpack_c(w), C(k.e, k.f));
      // hel store elided (ffv kernel writes hel=unset); ptcl store kept:
      // no device code writes ptcl=±W in the plan path (mirrors reference wrapper behavior).
      plan_apply_state(evt, base, plan_unpack_c(w), PLAN_SKIP,
                       plan_unpack_h(w));
      break;
    }
    case PLAN_OP_FFV_MASSLESS:
      // The h1==h2 veto is resolved at plan time; call the kernel directly.
      evaluate_massless_ffv_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)));
      // plan_apply_state elided: kernel already stores hel=unset, ptcl=p3
      break;
    case PLAN_OP_FFV_MASSIVE:
      evaluate_massive_ffv_vertex_kernel(
          evt, i, plan_unpack_a(w), plan_unpack_b(w), plan_unpack_c(w),
          static_cast<Ptcl_num>(plan_unpack_d(w)));
      // plan_apply_state elided: kernel already stores hel=unset, ptcl=p3
      break;
    case PLAN_OP_PROP: {
      const Plan_constant k {constants[plan_unpack_constant_index(w)]};
      apply_propagator_plan_kernel(evt, i, plan_unpack_a(w),
                                   static_cast<Ptcl_num>(plan_unpack_d(w)),
                                   k.e, k.f);
      // plan_apply_state elided: PLAN_SKIP/PLAN_SKIP no-op
      break;
    }
    case PLAN_OP_AUX_PROP:
      evaluate_massless_boson_propagator_kernel(evt, i, plan_unpack_a(w),
                                                plan_unpack_b(w));
      // plan_apply_state elided: PLAN_SKIP/PLAN_SKIP no-op
      break;
    case PLAN_OP_SET_STATE:
      plan_apply_state(evt, base, plan_unpack_a(w), plan_unpack_g(w),
                       plan_unpack_h(w));
      break;
    }
  }
}

// Fused per-event kernel: reset + prepare + perform + update_matrix_elements
// in a single launch. The internal_ptcl reset is done redundantly per
// thread for the thread's own helicity block (all lanes of a block write the
// same NO_PTCL values to the same slots), so each thread's subsequent reads
// are ordered after its own writes without any grid-wide synchronisation.
// Results are identical to running prepare_and_reset_kernel, perform_kernel
// and the update_matrix_element*_kernel back to back.
template <typename Permutations_t, typename event_data>
inline void fused_prepare_perform_update_kernel(
    const event_data& evt, int i, const Fused_qcd_group& group,
    const Permutations_t& perm, const int& perm_size,
    const bool& should_resolve_helicity,
    const Ptcl_num& active_neutral_gauge_boson,
    const bool& cached_summing,
    const sm_properties& smprops,
    const Plan_op_packed* plan_ops, const Plan_constant* plan_constants,
    const std::int32_t* plan_offsets,
    const int plan_n_hel_conf, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask = nullptr)
{
  if (evt.w(i) == 0.0)
    return;

  const int qcd_perm_idx {group.qcd_perm_idx};
  const double perm_sign {group.perm_sign};
  const int n_qed {group.qed_end - group.qed_begin};

  // Accumulate this QED group's matrix-element contributions in registers and
  // store the me/alt-me slots once at the end of the group, instead of a
  // global read-modify-write per permutation. Summation order is unchanged,
  // so results are bitwise identical (chunks with qed_base != 0 start from
  // the slot value, preserving the original left-to-right order).
  double acc_re {0.0}, acc_im {0.0}, acc_alt_re {0.0}, acc_alt_im {0.0};
  if (group.qed_base != 0) {
    acc_re = evt.me_real(i, qcd_perm_idx);
    acc_im = evt.me_imag(i, qcd_perm_idx);
    if (cached_summing) {
      acc_alt_re = evt.alt_me_real(i, qcd_perm_idx);
      acc_alt_im = evt.alt_me_imag(i, qcd_perm_idx);
    }
  }

  // Keep internal particle IDs and helicities in thread-private storage
  // whenever n_internal_states fits (N <= 12) so the global fallback path
  // never races across work-groups on shared Event_data::ptcl / hels arrays
  // across QED iterations or recursion diagonals.
  const bool use_local_meta {
      evt.n_internal_states <= LocalMetaRecursionState<event_data>::kMaxSlots};
  LocalMetaRecursionState<event_data> meta;
  if (use_local_meta) {
     meta.g = &evt;
     meta.n_ptcl = evt.n_ptcl;
     meta.n_internal_states = evt.n_internal_states;
     meta.batch_size = evt.batch_size;
     meta.n_helicity_blocks = evt.n_helicity_blocks;
  }

  for (int q {0}; q < n_qed; ++q) {
  const int perm_idx {group.qed_begin + q};
  const int final_idx {perm[perm_idx * perm_size]};
  const Ptcl_num pb {evt.ptcl(final_idx)};

  if (use_local_meta) {
     constexpr auto _NO_PTCL = NO_PTCL;
     for (int to {evt.n_ptcl - 1}; to < evt.n_ptcl * (evt.n_ptcl - 1) / 2; ++to) {
        meta.ptcl_arr[to] = _NO_PTCL;
     }

     prepare_momenta_kernel(meta, i, perm_idx, perm, perm_size, mom_mask);
     prepare_currents_kernel(meta, i, perm_idx, should_resolve_helicity, perm,
                             perm_size, smprops, cur_mask);

     for (int to {evt.n_ptcl - 1}; to < evt.n_internal_states; ++to) {
        meta.internal_c0(i, to, 0.0);
        meta.internal_c1(i, to, 0.0);
        meta.internal_c2(i, to, 0.0);
        meta.internal_c3(i, to, 0.0);
     }

     if (plan_ops != nullptr) {
        const int block {i / HELICITY_BLOCK_SIZE};
        const int local_block {plan_clamp_block(block, evt.n_helicity_blocks)};
        const int hel_raw {evt.hel_conf_idx(local_block)};
        const int hel_conf {hel_raw < 0 ? 0 : (hel_raw >= plan_n_hel_conf ? plan_n_hel_conf - 1 : hel_raw)};
        const int plan_idx {perm_idx * plan_n_hel_conf + hel_conf};
        const std::int32_t begin {plan_offsets[plan_idx]};
        const std::int32_t end {plan_offsets[plan_idx + 1]};
        execute_recursion_plan(meta, i, local_block, plan_ops + begin, end - begin,
                               plan_constants, smprops);
     } else {
        perform_kernel(meta, i, active_neutral_gauge_boson, smprops);
     }

     if (cached_summing) {
        accumulate_matrix_element_cached(meta, i, perm_sign, final_idx, pb, smprops,
                                         acc_re, acc_im, acc_alt_re, acc_alt_im);
     } else {
        accumulate_matrix_element(meta, i, perm_sign, final_idx, pb,
                                  should_resolve_helicity, smprops, acc_re, acc_im);
     }
  } else {
     {
       constexpr auto _NO_PTCL = NO_PTCL;
       const int ibase_self {evt.internal_base(i / HELICITY_BLOCK_SIZE)};
       for (int to {evt.n_ptcl - 1}; to < evt.n_ptcl * (evt.n_ptcl - 1) / 2; ++to) {
         evt.internal_ptcl_at(ibase_self, to, _NO_PTCL);
       }
     }

     prepare_momenta_kernel(evt, i, perm_idx, perm, perm_size, mom_mask);
     prepare_currents_kernel(evt, i, perm_idx, should_resolve_helicity, perm,
                             perm_size, smprops, cur_mask);

     for (int to {evt.n_ptcl - 1}; to < evt.n_internal_states; ++to) {
       evt.internal_c0(i, to, 0.0);
       evt.internal_c1(i, to, 0.0);
       evt.internal_c2(i, to, 0.0);
       evt.internal_c3(i, to, 0.0);
     }

     if (plan_ops != nullptr) {
       const int block {i / HELICITY_BLOCK_SIZE};
       const int local_block {plan_clamp_block(block, evt.n_helicity_blocks)};
       const int hel_raw {evt.hel_conf_idx(local_block)};
       const int hel_conf {hel_raw < 0 ? 0 : (hel_raw >= plan_n_hel_conf ? plan_n_hel_conf - 1 : hel_raw)};
       const int plan_idx {perm_idx * plan_n_hel_conf + hel_conf};
       const std::int32_t begin {plan_offsets[plan_idx]};
       const std::int32_t end {plan_offsets[plan_idx + 1]};
       execute_recursion_plan(evt, i, local_block, plan_ops + begin, end - begin,
                            plan_constants, smprops);
     } else {
       perform_kernel(evt, i, active_neutral_gauge_boson,
                      smprops);
     }

     if (cached_summing) {
       accumulate_matrix_element_cached(evt, i, perm_sign, final_idx, pb, smprops,
                                        acc_re, acc_im, acc_alt_re, acc_alt_im);
     } else {
       accumulate_matrix_element(evt, i, perm_sign, final_idx, pb,
                                 should_resolve_helicity, smprops, acc_re, acc_im);
     }
  }
  }  // end qed group loop

  evt.me_real(i, qcd_perm_idx) = acc_re;
  evt.me_imag(i, qcd_perm_idx) = acc_im;
  if (cached_summing) {
    evt.alt_me_real(i, qcd_perm_idx, acc_alt_re);
    evt.alt_me_imag(i, qcd_perm_idx, acc_alt_im);
  }
}

// Cached-external-state body for one QCD group. All QCD groups and QED
// permutations of an event share the same external state, so the caller loads
// it once and passes it in. The LocalRecursionState metadata and the plan's
// helicity-configuration index are also invariant across the QED loop.
template <int N, typename Permutations_t, typename event_data, bool DROP_PTCL>
inline void fused_prepare_perform_update_local_cached_body(
    const event_data& evt, int i, const Fused_qcd_group& group,
    const Permutations_t& perm, const int& perm_size,
    const bool& should_resolve_helicity,
    const Ptcl_num& active_neutral_gauge_boson,
    const bool& cached_summing,
    const sm_properties& smprops,
    const Plan_op_packed* plan_ops, const Plan_constant* plan_constants,
    const std::int32_t* plan_offsets,
    const int plan_n_hel_conf, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask, const Local_external_state<N>& ext,
    const int local_block, const int hel_conf)
{
  const int qcd_perm_idx {group.qcd_perm_idx};
  const double perm_sign {group.perm_sign};
  const int n_qed {group.qed_end - group.qed_begin};
  const int n_states {evt.n_internal_states};
  constexpr int final_current {N * (N - 1) / 2 - 1};

  // Accumulate this QED group's matrix-element contributions in registers and
  // store the me/alt-me slots once at the end of the group, instead of a
  // global read-modify-write per permutation. Summation order is unchanged,
  // so results are bitwise identical (chunks with qed_base != 0 start from
  // the slot value, preserving the original left-to-right order).
  double acc_re {0.0}, acc_im {0.0}, acc_alt_re {0.0}, acc_alt_im {0.0};
  if (group.qed_base != 0) {
    acc_re = evt.me_real(i, qcd_perm_idx);
    acc_im = evt.me_imag(i, qcd_perm_idx);
    if (cached_summing) {
      acc_alt_re = evt.alt_me_real(i, qcd_perm_idx);
      acc_alt_im = evt.alt_me_imag(i, qcd_perm_idx);
    }
  }

  LocalRecursionState<N, event_data, DROP_PTCL> loc;
  loc.g = &evt;
  loc.i = i;
  loc.block = i / HELICITY_BLOCK_SIZE;
  loc.n_internal_states = n_states;
  loc.batch_size = evt.batch_size;
  loc.n_helicity_blocks = evt.n_helicity_blocks;
  // Plan mode never reads internal_ptcl (finding-191): the DROP_PTCL
  // template instantiation compiles the ptcl array out entirely; the runtime
  // flag additionally suppresses stores in the mixed instantiation.
  loc.drop_ptcl = DROP_PTCL || (plan_ops != nullptr);

  for (int q {0}; q < n_qed; ++q) {
    const int perm_idx {group.qed_begin + q};
    const int final_idx {perm[perm_idx * perm_size]};
    const Ptcl_num pb {ext.ptcl[final_idx]};
    const std::uint64_t cur_mask_v {cur_mask ? cur_mask[perm_idx]
                                             : ~std::uint64_t {0}};

    if constexpr (!DROP_PTCL) {
      if (!loc.drop_ptcl) {
        constexpr auto _NO_PTCL = NO_PTCL;
#pragma unroll
        for (int to {N - 1};
             to < LocalRecursionState<N, event_data, DROP_PTCL>::kSlots; ++to) {
          if (to >= n_states)
            break;
          loc.ptcl_arr[to] = _NO_PTCL;
        }
      }
    }

    prepare_local_inputs_cached<N>(loc, loc.i, perm_idx, perm, perm_size,
                                 ext, mom_mask, cur_mask);

    // Only currents that a plan op can read need a defined zero initial
    // value. The final current is contracted directly by
    // accumulate_matrix_element*, so it must always be initialised even when
    // it is not an input of another plan op (the auxiliary photon slot, when
    // present, is already in cur_mask via PLAN_OP_AUX_PROP).
#pragma unroll
    for (int to {N - 1};
         to < LocalRecursionState<N, event_data, DROP_PTCL>::kSlots; ++to) {
      if (to >= n_states)
        break;
      if (to != final_current && cur_mask && !((cur_mask_v >> to) & 1ull))
        continue;
      loc.internal_c0(loc.i, to, C(0.0, 0.0));
      loc.internal_c1(loc.i, to, C(0.0, 0.0));
      loc.internal_c2(loc.i, to, C(0.0, 0.0));
      loc.internal_c3(loc.i, to, C(0.0, 0.0));
    }

    if (plan_ops != nullptr) {
      const int plan_idx {perm_idx * plan_n_hel_conf + hel_conf};
      const std::int32_t begin {plan_offsets[plan_idx]};
      const std::int32_t end {plan_offsets[plan_idx + 1]};
      execute_recursion_plan(loc, loc.i, local_block, plan_ops + begin,
                             end - begin, plan_constants, smprops);
    }
    else {
      perform_kernel(loc, loc.i, active_neutral_gauge_boson, smprops);
    }

    if (cached_summing) {
      accumulate_matrix_element_cached_from_external<N>(
          loc, loc.i, perm_sign, final_idx, pb, ext, smprops,
          acc_re, acc_im, acc_alt_re, acc_alt_im);
    }
    else {
      accumulate_matrix_element_from_external<N>(
          loc, loc.i, perm_sign, final_idx, pb, ext, acc_re, acc_im);
    }
  }  // end qed group loop

  evt.me_real(i, qcd_perm_idx) = acc_re;
  evt.me_imag(i, qcd_perm_idx) = acc_im;
  if (cached_summing) {
    evt.alt_me_real(i, qcd_perm_idx, acc_alt_re);
    evt.alt_me_imag(i, qcd_perm_idx, acc_alt_im);
  }
}

// Entry point for a caller-provided external state.  The external state is
// invariant across all QCD groups of an event, so a work-group that spans the
// group dimension can stage it once per event in SLM and share it.
template <int N, typename Permutations_t, typename event_data, bool DROP_PTCL = false>
inline void fused_prepare_perform_update_local_cached_entry(
    const event_data& evt, int i, const Fused_qcd_group& group,
    const Permutations_t& perm, const int& perm_size,
    const bool& should_resolve_helicity,
    const Ptcl_num& active_neutral_gauge_boson,
    const bool& cached_summing,
    const sm_properties& smprops,
    const Plan_op_packed* plan_ops, const Plan_constant* plan_constants,
    const std::int32_t* plan_offsets,
    const int plan_n_hel_conf, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask, const Local_external_state<N>& ext)
{
  const int block {i / HELICITY_BLOCK_SIZE};
  const int local_block {plan_clamp_block(block, evt.n_helicity_blocks)};
  int hel_conf {0};
  if (plan_ops != nullptr) {
    const int hel_raw {evt.hel_conf_idx(local_block)};
    hel_conf = hel_raw < 0
                   ? 0
                   : (hel_raw >= plan_n_hel_conf ? plan_n_hel_conf - 1
                                                 : hel_raw);
  }

  fused_prepare_perform_update_local_cached_body<N, Permutations_t, event_data,
                                                 DROP_PTCL>(
      evt, i, group, perm, perm_size, should_resolve_helicity,
      active_neutral_gauge_boson, cached_summing, smprops, plan_ops,
      plan_constants, plan_offsets, plan_n_hel_conf, mom_mask, cur_mask, ext,
      local_block, hel_conf);
}

// Single-group entry point: preserve the existing call interface while also
// removing redundant external loads across the group's QED permutations.
template <int N, typename Permutations_t, typename event_data, bool DROP_PTCL = false>
inline void fused_prepare_perform_update_local_kernel(
    const event_data& evt, int i, const Fused_qcd_group& group,
    const Permutations_t& perm, const int& perm_size,
    const bool& should_resolve_helicity,
    const Ptcl_num& active_neutral_gauge_boson,
    const bool& cached_summing,
    const sm_properties& smprops,
    const Plan_op_packed* plan_ops, const Plan_constant* plan_constants,
    const std::int32_t* plan_offsets,
    const int plan_n_hel_conf, const std::uint64_t* mom_mask,
    const std::uint64_t* cur_mask = nullptr)
{
  if (evt.w(i) == 0.0)
    return;

  Local_external_state<N> ext;
  load_local_external_state<N>(evt, i, should_resolve_helicity, smprops, ext);

  fused_prepare_perform_update_local_cached_entry<N, Permutations_t, event_data,
                                                  DROP_PTCL>(
      evt, i, group, perm, perm_size, should_resolve_helicity,
      active_neutral_gauge_boson, cached_summing, smprops, plan_ops,
      plan_constants, plan_offsets, plan_n_hel_conf, mom_mask, cur_mask, ext);
}

#endif
