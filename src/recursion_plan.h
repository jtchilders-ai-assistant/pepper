/*
 * Precomputed static vertex schedule for BG_recursion ("track-1").
 *
 * For a fixed flavour channel the external particle types, the permutation
 * and the helicity configuration are all known before the batch is started.
 * The whole decision structure of perform_kernel (which 3- and 4-point
 * vertices fire, which slot is readonly, which propagators are needed, which
 * vertices are identically zero, ...) therefore depends only on
 *   (external ptcl sequence, permutation index, helicity configuration).
 *
 * We simulate the recursion on the host with those inputs and record the
 * exact sequence of operations the device must execute.
 *
 *   * Vertex op: the vertex has (provably) non-zero inputs; the device runs
 *     the full vertex math.
 *   * PLAN_OP_SET_STATE: the vertex fires in the reference implementation
 *     (helicity gates pass) but at least one input current is identically
 *     zero, so the vertex adds +0.0 to the current. Only the vertex's
 *     internal_helicity / internal_ptcl side effects are replayed, keeping
 *     the device state bitwise identical to the reference while skipping the
 *     vector arithmetic.
 *   * Helicity-vetoed vertices (e.g. ff* with h1 == h2) are emitted as
 *     SET_STATE ops carrying exactly the side effects the reference writes
 *     (usually ptcl <- NO_PTCL, helicity untouched), or nothing when the
 *     reference writes nothing.
 *
 * Every op carries its (plan-time-known) internal_helicity / internal_ptcl
 * side effects in fields g/h, which the device applies after the op body,
 * matching the reference kernels exactly.
 *
 * Op encoding (Plan_op):
 *   code : Plan_op_code
 *   a,b,c,d : op operands (see below)
 *   e : coupling for PLAN_OP_QGQ_* (pure imaginary i*e, since the reference
 *       coupling is C(0,1) scaled by real factors)
 *   g : internal_helicity to write after the op, or PLAN_SKIP
 *   h : internal_ptcl   to write after the op, or PLAN_SKIP
 *
 * Ops:
 *   PLAN_OP_GGG          a=i1 b=i2 c=cur
 *   PLAN_OP_GGGG         a=i1 b=ia c=ib d=cur
 *   PLAN_OP_QGQ_MASSLESS a=i1 b=i2 c=cur d=fermion ptcl (signed) e=im(coupling)
 *   PLAN_OP_QGQ_MASSIVE  a=i1 b=i2 c=cur d=fermion ptcl (signed) e=im(coupling)
 *   PLAN_OP_FFZ          a=i1 b=i2 c=cur d=variant (0: e- q (-1,-1/2); 1: nu (0,+1/2))
 *   PLAN_OP_FFW          a=i1 b=i2 c=cur
 *   PLAN_OP_FFV_MASSLESS a=i1 b=i2 c=cur d=p3   (h1==h2 veto resolved at build time)
 *   PLAN_OP_FFV_MASSIVE  a=i1 b=i2 c=cur d=p3
 *   PLAN_OP_FFZ          a=i1 b=i2 c=cur d=variant (0: e- q (-1,-1/2); 1: nu (0,+1/2));
 *                        e/f = baked complex coupling for the (h1, variant) pair;
 *                        i.e. e=Re, f=Im; the device no longer reads smprops
 *   PLAN_OP_FZF          a=i1 b=i2 c=cur d=p1; e/f = baked complex coupling
 *                        (from h1, p at plan time)
 *   PLAN_OP_FWF          a=i1 b=i2 c=cur d=p1; e/f = C(0,1)*g_wff (veto at plan time)
 *   PLAN_OP_FZF/FWF/FFW: e/f hold the complex coupling; device reads no smprops
 *   PLAN_OP_PROP         a=slot d=ptcl (PHOTON_AND_Z pre-mapped to Z);
 *                        e/f = complex mass^2 (e = m^2, f = -m*width); (0,0) => massless
 *   PLAN_OP_AUX_PROP     a=cur b=aux slot (photon propagator of the Z slot)
 *   PLAN_OP_SET_STATE    a=slot; only g/h side effects
 */

#ifndef PEPPER_RECURSION_PLAN_H
#define PEPPER_RECURSION_PLAN_H

#include "sm.h"

#include <cstdint>
#include <limits>
#include <vector>

struct Plan_op {
  std::int32_t code;
  std::int32_t a, b, c, d;
  double e, f;
  std::int32_t g, h;
};

inline constexpr std::int32_t PLAN_SKIP = std::numeric_limits<std::int32_t>::min();

enum Plan_op_code : std::int32_t {
  PLAN_OP_GGG = 0,
  PLAN_OP_GGGG = 1,
  PLAN_OP_QGQ_MASSLESS = 2,
  PLAN_OP_QGQ_MASSIVE = 3,
  PLAN_OP_FFZ = 4,
  PLAN_OP_FWF = 5,
  PLAN_OP_FFV_MASSLESS = 6,
  PLAN_OP_FFV_MASSIVE = 7,
  PLAN_OP_PROP = 8,
  PLAN_OP_AUX_PROP = 9,
  PLAN_OP_FFW = 10,
  PLAN_OP_FZF = 11,
  PLAN_OP_SET_STATE = 12,
};

struct Recursion_plan_store {
  // Flat device storage.
  Kokkos::View<Plan_op*, Kokkos::DefaultExecutionSpace> ops;
  Kokkos::View<std::int32_t*, Kokkos::DefaultExecutionSpace> offsets; // size n_perm * n_hel_conf + 1
  // Per-permutation bitmask of internal momentum slots read by the plan
  // (transitively closed over the sum dependencies). Bit s set <=> slot s
  // must be computed. All-ones when n_internal_states > 64.
  Kokkos::View<std::uint64_t*, Kokkos::DefaultExecutionSpace> mom_mask; // size n_perm
  // Per-permutation bitmask of internal current slots read by at least one
  // op of the plan (no transitive closure: currents are not sums of slots).
  // Bit s <=> some op reads slot s's current. All-ones when n_internal_states > 64.
  Kokkos::View<std::uint64_t*, Kokkos::DefaultExecutionSpace> cur_mask; // size n_perm
  int n_hel_conf {0};
  int n_perm {0};
  bool valid {false};
};

// Build (once) the plan store for the given external particle list.
// Returns nullptr if planning is impossible (e.g. too many helicity configs).
const Recursion_plan_store*
recursion_plan_build(const std::vector<Ptcl_num>& ext_ptcl, // external particle types, unpermuted order
                     int n_ptcl,
                     int n_internal_states,
                     int n_perm,
                     const std::vector<int>& perm_flat,     // perm_idx * perm_size + j
                     int perm_size,
                     Ptcl_num active_neutral_gauge_boson,
                     int min_row, int min_column);

#endif
