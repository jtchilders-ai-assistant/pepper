/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Pepper swarm
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Local (per-thread) recursion state for the fused BG recursion kernel.
 *
 * The fused_prepare_perform_update kernel keeps every quantity it needs
 * (internal momenta, currents, particle ids and helicities) in a fixed-size
 * local array instead of the global scratch views. All slot indices are
 * compile-time constants once the calling loops are unrolled with N as a
 * template parameter, so the arrays can be register-promoted (or at worst
 * held in fast local/SLM storage) instead of round-tripping through HBM.
 *
 * The interface intentionally mirrors the subset of Event_data used by the
 * recursion kernels so the existing vertex/propagator evaluation functions
 * can operate on it unchanged. External inputs (external momenta, external
 * currents, external helicities) and the final matrix-element outputs are
 * still read from / written to the global views.
 */

#ifndef PEPPER_LOCAL_RECURSION_H
#define PEPPER_LOCAL_RECURSION_H

#include "cvec4.h"
#include "helicity.h"
#include "sm.h"
#include "vec4.h"

#include <cstdint>

template <int N, typename GlobalEvt, bool DROP_PTCL = false>
struct LocalRecursionState {
  static constexpr int kN = N;
  static constexpr int kSlots = (N * (N - 1)) / 2 + 1;

  const GlobalEvt* g;
  int i;
  int block;
  int n_internal_states;
  int batch_size;
  int n_helicity_blocks;

  static constexpr int n_ptcl = N;

  mutable Vec4 p_arr[kSlots];
  mutable CVec4 c_arr[kSlots];
  // In DROP_PTCL mode (plan path, verified dead by finding-191) the array is
  // compiled out entirely so it consumes no registers and emits no stores.
  mutable Ptcl_num ptcl_arr[DROP_PTCL ? 1 : kSlots];
  mutable Helicity hel_arr[kSlots];

  // When true, all internal_ptcl writes are dropped. Sound only when the
  // caller guarantees no one reads internal_ptcl afterwards (true in the
  // plan path: ptcl ids are baked into the plan ops and update_matrix_element
  // never reads them). Helicities are always written/read as usual.
  mutable bool drop_ptcl{false};

  // The local state is per-thread and indexed directly by internal slot, so
  // the helicity-block base used by the global views is 0 here. These mirror
  // the internal_base / internal_ptcl_at / internal_helicity_at accessors of
  // Event_data so the shared vertex/propagator kernels compile against both.
  inline int internal_base(const int&) const { return 0; }
  inline void internal_ptcl_at(const int, const int& p,
                                               const Ptcl_num& val) const
  {
    if constexpr (!DROP_PTCL) {
      if (!drop_ptcl) ptcl_arr[p] = val;
    } else {
      (void) p; (void) val;
    }
  }
  inline Ptcl_num internal_ptcl_at(const int, const int& p) const
  {
    if constexpr (DROP_PTCL) {
      (void) p;
      return NO_PTCL;  // plan path never reads ptcl (finding-191)
    } else {
      return ptcl_arr[p];
    }
  }
  inline void internal_helicity_at(const int, const int& p,
                                                   const Helicity& hel) const
  {
    hel_arr[p] = hel;
  }
  inline Helicity internal_helicity_at(const int, const int& p) const
  {
    return hel_arr[p];
  }

  inline int auxiliary_photon_current_idx() const
  {
    return n_internal_states - 1;
  }

  // --- weights ---------------------------------------------------------
  inline double w(const int& evt_) const { return g->w(evt_); }

  // --- external momenta (global, read only) ----------------------------
  inline double e(const int& evt_, const int& idx) const { return g->e(evt_, idx); }
  inline double px(const int& evt_, const int& idx) const { return g->px(evt_, idx); }
  inline double py(const int& evt_, const int& idx) const { return g->py(evt_, idx); }
  inline double pz(const int& evt_, const int& idx) const { return g->pz(evt_, idx); }

  // --- internal momenta (local) ----------------------------------------
  inline void internal_e(const int&, const int& idx, const double& val) const { p_arr[idx][0] = val; }
  inline double internal_e(const int&, const int& idx) const { return p_arr[idx][0]; }
  inline void internal_px(const int&, const int& idx, const double& val) const { p_arr[idx][1] = val; }
  inline double internal_px(const int&, const int& idx) const { return p_arr[idx][1]; }
  inline void internal_py(const int&, const int& idx, const double& val) const { p_arr[idx][2] = val; }
  inline double internal_py(const int&, const int& idx) const { return p_arr[idx][2]; }
  inline void internal_pz(const int&, const int& idx, const double& val) const { p_arr[idx][3] = val; }
  inline double internal_pz(const int&, const int& idx) const { return p_arr[idx][3]; }
  inline Vec4 internal_p(const int&, const int& idx) const { return p_arr[idx]; }

  // --- external currents (global, read only) ---------------------------
  inline C c0(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c0(evt_, idx, helicity); }
  inline C c1(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c1(evt_, idx, helicity); }
  inline C c2(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c2(evt_, idx, helicity); }
  inline C c3(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c3(evt_, idx, helicity); }
  inline CVec4 c(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c(evt_, idx, helicity); }

  // --- internal currents (local) ----------------------------------------
  inline void internal_c0(const int&, const int& idx, const C& val) const { c_arr[idx][0] = val; }
  inline C internal_c0(const int&, const int& idx) const { return c_arr[idx][0]; }
  inline void internal_c1(const int&, const int& idx, const C& val) const { c_arr[idx][1] = val; }
  inline C internal_c1(const int&, const int& idx) const { return c_arr[idx][1]; }
  inline void internal_c2(const int&, const int& idx, const C& val) const { c_arr[idx][2] = val; }
  inline C internal_c2(const int&, const int& idx) const { return c_arr[idx][2]; }
  inline void internal_c3(const int&, const int& idx, const C& val) const { c_arr[idx][3] = val; }
  inline C internal_c3(const int&, const int& idx) const { return c_arr[idx][3]; }
  inline CVec4 internal_c(const int&, const int& idx) const { return c_arr[idx]; }
  inline void set_internal_c(const int&, const int& idx, const CVec4& val) const { c_arr[idx] = val; }

  // --- particle types ----------------------------------------------------
  // Global external particle types (read only); called as evt.ptcl(idx).
  inline Ptcl_num ptcl(const int& idx) const { return g->ptcl(idx); }

  inline void internal_ptcl(const int&, const int& idx, const Ptcl_num& val) const
  {
    if constexpr (!DROP_PTCL) {
      if (!drop_ptcl) ptcl_arr[idx] = val;
    } else {
      (void) idx; (void) val;
    }
  }
  inline Ptcl_num internal_ptcl(const int&, const int& idx) const { return internal_ptcl_at(0, idx); }
  inline Ptcl_num internal_ptcl(const int& idx) const { return internal_ptcl_at(0, idx); }

  // --- helicities --------------------------------------------------------
  inline Helicity helicity(const int& blk, const int& idx) const { return g->helicity(blk, idx); }
  inline void internal_helicity(const int&, const int& idx, const Helicity& val) const { hel_arr[idx] = val; }
  inline Helicity internal_helicity(const int&, const int& idx) const { return hel_arr[idx]; }

  // --- matrix elements (global output) -----------------------------------
  inline double& me_real(const int& evt_, const int& perm) const { return g->me_real(evt_, perm); }
  inline double& me_imag(const int& evt_, const int& perm) const { return g->me_imag(evt_, perm); }
  inline double alt_me_real(const int& evt_, const int& perm) const { return g->alt_me_real(evt_, perm); }
  inline void alt_me_real(const int& evt_, const int& perm, const double& val) const { g->alt_me_real(evt_, perm, val); }
  inline double alt_me_imag(const int& evt_, const int& perm) const { return g->alt_me_imag(evt_, perm); }
  inline void alt_me_imag(const int& evt_, const int& perm, const double& val) const { g->alt_me_imag(evt_, perm, val); }
};

// Lightweight per-thread metadata wrapper for the global fallback path
// (fused_prepare_perform_update_kernel when N >= 9 or when both
// LocalRecursionState and recursion_plan are disabled). Momenta and currents
// remain in global Event_data storage, while internal particle IDs and
// internal helicities stay strictly thread-private to eliminate cross-workgroup
// data races on shared Event_data::ptcl / Event_data::hels arrays.
template <typename GlobalEvt>
struct LocalMetaRecursionState {
   static constexpr int kMaxSlots = 67;  // supports up to N = 12 (12*11/2 + 1)

   const GlobalEvt* g;
   int n_ptcl;
   int n_internal_states;
   int batch_size;
   int n_helicity_blocks;

   mutable Ptcl_num ptcl_arr[kMaxSlots];
   mutable Helicity hel_arr[kMaxSlots];

   inline int internal_base(const int&) const { return 0; }
   inline void internal_ptcl_at(const int, const int& p,
                                const Ptcl_num& val) const { ptcl_arr[p] = val; }
   inline Ptcl_num internal_ptcl_at(const int, const int& p) const { return ptcl_arr[p]; }
   inline void internal_helicity_at(const int, const int& p,
                                    const Helicity& hel) const { hel_arr[p] = hel; }
   inline Helicity internal_helicity_at(const int, const int& p) const { return hel_arr[p]; }

   inline int auxiliary_photon_current_idx() const { return g->auxiliary_photon_current_idx(); }
   inline double w(const int& evt_) const { return g->w(evt_); }
   inline int hel_conf_idx(const int& blk) const { return g->hel_conf_idx(blk); }

   inline double e(const int& evt_, const int& idx) const { return g->e(evt_, idx); }
   inline double px(const int& evt_, const int& idx) const { return g->px(evt_, idx); }
   inline double py(const int& evt_, const int& idx) const { return g->py(evt_, idx); }
   inline double pz(const int& evt_, const int& idx) const { return g->pz(evt_, idx); }

   inline void internal_e(const int& evt_, const int& idx, const double& val) const { g->internal_e(evt_, idx, val); }
   inline double internal_e(const int& evt_, const int& idx) const { return g->internal_e(evt_, idx); }
   inline void internal_px(const int& evt_, const int& idx, const double& val) const { g->internal_px(evt_, idx, val); }
   inline double internal_px(const int& evt_, const int& idx) const { return g->internal_px(evt_, idx); }
   inline void internal_py(const int& evt_, const int& idx, const double& val) const { g->internal_py(evt_, idx, val); }
   inline double internal_py(const int& evt_, const int& idx) const { return g->internal_py(evt_, idx); }
   inline void internal_pz(const int& evt_, const int& idx, const double& val) const { g->internal_pz(evt_, idx, val); }
   inline double internal_pz(const int& evt_, const int& idx) const { return g->internal_pz(evt_, idx); }
   inline Vec4 internal_p(const int& evt_, const int& idx) const { return g->internal_p(evt_, idx); }

   inline C c0(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c0(evt_, idx, helicity); }
   inline C c1(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c1(evt_, idx, helicity); }
   inline C c2(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c2(evt_, idx, helicity); }
   inline C c3(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c3(evt_, idx, helicity); }
   inline CVec4 c(const int& evt_, const int& idx, Helicity helicity = Helicity::unset) const { return g->c(evt_, idx, helicity); }

   inline void internal_c0(const int& evt_, const int& idx, const C& val) const { g->internal_c0(evt_, idx, val); }
   inline C internal_c0(const int& evt_, const int& idx) const { return g->internal_c0(evt_, idx); }
   inline void internal_c1(const int& evt_, const int& idx, const C& val) const { g->internal_c1(evt_, idx, val); }
   inline C internal_c1(const int& evt_, const int& idx) const { return g->internal_c1(evt_, idx); }
   inline void internal_c2(const int& evt_, const int& idx, const C& val) const { g->internal_c2(evt_, idx, val); }
   inline C internal_c2(const int& evt_, const int& idx) const { return g->internal_c2(evt_, idx); }
   inline void internal_c3(const int& evt_, const int& idx, const C& val) const { g->internal_c3(evt_, idx, val); }
   inline C internal_c3(const int& evt_, const int& idx) const { return g->internal_c3(evt_, idx); }
   inline CVec4 internal_c(const int& evt_, const int& idx) const { return g->internal_c(evt_, idx); }
   inline void set_internal_c(const int& evt_, const int& idx, const CVec4& val) const { g->set_internal_c(evt_, idx, val); }

   inline Ptcl_num ptcl(const int& idx) const { return g->ptcl(idx); }
   inline void internal_ptcl(const int&, const int& idx, const Ptcl_num& val) const { ptcl_arr[idx] = val; }
   inline Ptcl_num internal_ptcl(const int&, const int& idx) const { return ptcl_arr[idx]; }
   inline Ptcl_num internal_ptcl(const int& idx) const { return ptcl_arr[idx]; }

   inline Helicity helicity(const int& blk, const int& idx) const { return g->helicity(blk, idx); }
   inline void internal_helicity(const int&, const int& idx, const Helicity& val) const { hel_arr[idx] = val; }
   inline Helicity internal_helicity(const int&, const int& idx) const { return hel_arr[idx]; }

   inline double& me_real(const int& evt_, const int& perm) const { return g->me_real(evt_, perm); }
   inline double& me_imag(const int& evt_, const int& perm) const { return g->me_imag(evt_, perm); }
   inline double alt_me_real(const int& evt_, const int& perm) const { return g->alt_me_real(evt_, perm); }
   inline void alt_me_real(const int& evt_, const int& perm, const double& val) const { g->alt_me_real(evt_, perm, val); }
   inline double alt_me_imag(const int& evt_, const int& perm) const { return g->alt_me_imag(evt_, perm); }
   inline void alt_me_imag(const int& evt_, const int& perm, const double& val) const { g->alt_me_imag(evt_, perm, val); }
};

#endif
