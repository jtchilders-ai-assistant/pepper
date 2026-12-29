// Host-side static planner for the BG_recursion perform step.
//
// Re-implements, at plan time, the exact logic of perform_kernel() (see
// recursion_kernel.h), resolving every decision that depends only on
// (external particle types, permutation, helicity configuration):
//
//   * which 3-/4-point vertices fire (dispatch on particle types,
//     helicity-selection rules, readonly slots),
//   * which of those produce a provably zero current (a vertex output is a
//     sum of products each containing every input current, so one zero input
//     annihilates the whole vertex),
//   * which propagators are applied afterwards,
//   * the internal_helicity / internal_ptcl side effects each vertex has
//     (tracked exactly, so the device state matches the reference bitwise).
//
// The device then executes the emitted op list with no particle-type
// dispatch, no ptcl/helicity loads for control flow, and zero vector math
// for vertices with a dead (zero) input current.  Op order matches the
// reference evaluation order exactly, so every surviving op sees the same
// operand values as in the reference implementation.

#include "recursion_plan.h"
#include "sycl_engine/sycl_context.h"
#include <sycl/sycl.hpp>

#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

enum : int { HEL_MINUS = 0, HEL_PLUS = 1, HEL_UNSET = -1 };

struct Sim_state {
  int n_ptcl = 0;
  int n_internal = 0;
  int aux_idx = -1; // auxiliary photon current slot (-1 if none)
  std::vector<Ptcl_num> ptcl;
  std::vector<int> hel;       // HEL_* (concrete values, never symbolic)
  std::vector<char> nonzero;  // current known to be non-zero?
};

struct Emit {
  std::vector<Plan_op> ops;
  void op(Plan_op_code code, std::int32_t a, std::int32_t b, std::int32_t c,
          std::int32_t d, double e, double f, std::int32_t g, std::int32_t h)
  {
    ops.push_back(Plan_op{static_cast<std::int32_t>(code), a, b, c, d, e, f, g, h});
  }
};

bool plan_op_uses_constants(std::int32_t code)
{
  switch (static_cast<Plan_op_code>(code)) {
    case PLAN_OP_QGQ_MASSLESS:
    case PLAN_OP_QGQ_MASSIVE:
    case PLAN_OP_FFZ:
    case PLAN_OP_FWF:
    case PLAN_OP_FZF:
    case PLAN_OP_FFW:
    case PLAN_OP_PROP:
      return true;
    default:
      return false;
  }
}

std::uint64_t plan_double_bits(double x)
{
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

// Pack the static operands into the 8-byte device representation. Returns
// false for an out-of-range operand; the caller then leaves ops == nullptr so
// the reference kernel is used, preserving correctness for any future process
// whose state space outgrows the compact encoding.
bool pack_plan_op(const Plan_op& o, std::uint32_t constant_index,
                  Plan_op_packed& packed)
{
  if (o.code < 0 || o.code > 15)
    return false;
  if (o.a < 0 || o.a > 127 || o.b < 0 || o.b > 127 || o.c < 0 || o.c > 127)
    return false;
  if (o.d < -128 || o.d > 127)
    return false;
  if (constant_index >= (std::uint32_t{1} << 21))
    return false;

  std::uint32_t g;
  if (o.g == PLAN_SKIP)
    g = 3;
  else if (o.g >= -1 && o.g <= 1)
    g = static_cast<std::uint32_t>(o.g + 1);
  else
    return false;

  std::uint32_t h;
  if (o.h == PLAN_SKIP)
    h = 0x80;
  else if (o.h > -128 && o.h <= 127)
    h = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
        static_cast<std::int8_t>(o.h)));
  else
    return false;

  packed.word = (static_cast<std::uint64_t>(o.code) & 0xFull) |
                (static_cast<std::uint64_t>(o.a) << 4) |
                (static_cast<std::uint64_t>(o.b) << 11) |
                (static_cast<std::uint64_t>(o.c) << 18) |
                (static_cast<std::uint64_t>(static_cast<std::uint8_t>(
                     static_cast<std::int8_t>(o.d))) << 25) |
                (static_cast<std::uint64_t>(g) << 33) |
                (static_cast<std::uint64_t>(h) << 35) |
                (static_cast<std::uint64_t>(constant_index) << 43);
  return true;
}

// Exact copies of the index helpers from recursion.h (kept verbatim).
inline int index_of(int k, int l, int n)
{
  const int m = l - k + 1;
  return n * (m - 1) + k - (m * (m - 1)) / 2;
}
inline int row_of(int k, int n) { return (n - 1) - k - 1; }
inline bool is_readonly(int m, int k, int n, int min_row, int min_column)
{
  return ((min_row != 0 && row_of(k, n) < min_row) ||
          (min_column != 0 && (k + m) < min_column));
}

// Decode external helicity for particle p from the configuration word,
// replicating calculate_helicity() (helicity.h): the lowest bits are
// flipped for the two incoming legs.
inline int decode_helicity(int hel_conf, int p)
{
  int h = (hel_conf >> p) & 1; // 1 -> plus, 0 -> minus
  if (p < 2)
    h = 1 - h;
  return h ? HEL_PLUS : HEL_MINUS;
}

struct Plan_builder {
  int n_ptcl;
  int n_internal;
  int aux_idx;
  int min_row, min_column;
  Ptcl_num active_nGB;
  const sm_properties& smprops;

  // Set when the plan would have to reference the auxiliary photon slot but
  // the configuration has none (n_lepton_pairs == 0).  The reference kernel
  // still runs in that case (reading whatever index
  // auxiliary_photon_current_idx() returns), so the only safe answer is to
  // abandon planning entirely and fall back to the reference path.
  bool missing_aux = false;

  Emit out;
  Sim_state st;

  void init(const std::vector<Ptcl_num>& ext_ptcl,
            const std::vector<int>& perm, int perm_offset, int perm_size,
            int hel_conf)
  {
    st.n_ptcl = n_ptcl;
    st.n_internal = n_internal;
    st.aux_idx = aux_idx;
    st.ptcl.assign(n_internal, NO_PTCL);
    st.hel.assign(n_internal, HEL_UNSET);
    st.nonzero.assign(n_internal, 0);
    // prepare_currents_kernel: slots [0, n_ptcl-1) hold the permuted
    // external legs.  The auxiliary slot (if present) is never written by
    // prepare_currents_kernel.
    for (int to = 0; to < n_ptcl - 1; ++to) {
      const int from = perm[perm_offset + to + 1];
      st.ptcl[to] = ext_ptcl[from];
      st.hel[to] = decode_helicity(hel_conf, from);
      st.nonzero[to] = 1;
    }
  }

  // Emit an op with side effects, or a bare SET_STATE when the vertex body
  // is provably a zero-vector addition. `code == PLAN_OP_SET_STATE` means no
  // vertex body is executed. hel/h -> PLAN_SKIP members leave that state
  // untouched, matching the reference op-by-op.
  void emit(Plan_op_code code, std::int32_t a, std::int32_t b, std::int32_t c,
            std::int32_t d, double e, std::int32_t slot, int hel_after /*PLAN_SKIP-aware*/,
            std::int32_t ptcl_after /*PLAN_SKIP-aware*/, bool full,
            double f = 0.0)
  {
    const std::int32_t g = hel_after;
    const std::int32_t h = ptcl_after;
    if (full) {
      out.op(code, a, b, c, d, e, f, g, h);
    } else {
      out.op(PLAN_OP_SET_STATE, slot, 0, 0, 0, 0.0, 0.0, g, h);
    }
    if (g != PLAN_SKIP)
      st.hel[slot] = g;
    if (h != PLAN_SKIP)
      st.ptcl[slot] = static_cast<Ptcl_num>(h);
    if (full)
      st.nonzero[slot] = 1;
  }

  void set_state(int slot, int hel /*HEL_* or PLAN_SKIP*/, std::int32_t ptcl /*PLAN_SKIP or ptcl*/)
  {
    out.op(PLAN_OP_SET_STATE, slot, 0, 0, 0, 0.0, 0.0,
           static_cast<std::int32_t>(hel), ptcl);
    if (hel != PLAN_SKIP)
      st.hel[slot] = hel;
    if (ptcl != PLAN_SKIP)
      st.ptcl[slot] = static_cast<Ptcl_num>(ptcl);
  }

  // ---- vertex emitters -----------------------------------------------------
  // In every emit_* below, `legs_ok` == all input currents provably nonzero.
  // The emitted op still carries the reference's hel/ptcl side effects, so
  // either form leaves the device in the reference state.

  void emit_ggg(int i1, int i2, int cur, bool legs_ok)
  {
    emit(PLAN_OP_GGG, i1, i2, cur, 0, 0.0, cur, HEL_UNSET,
         static_cast<std::int32_t>(GLUON), legs_ok);
  }

  void emit_gggg(int i1, int i2, int i3, int cur, bool legs_ok)
  {
    emit(PLAN_OP_GGGG, i1, i2, i3, cur, 0.0, cur, HEL_UNSET,
         static_cast<std::int32_t>(GLUON), legs_ok);
  }

  // evaluate_massless/massive_qgq_vertex_kernel + coupling from
  // evaluate_fvf_vertex. `coupling` is the (pure imaginary) i*magnitude:
  // the reference builds C(0,1) and scales by real factors.
  void emit_qgq(int i1, int i2, int cur, Ptcl_num p_fermion,
                double imag_coupling, bool legs_ok)
  {
    const double m {smprops.hmass(p_fermion)};
    const bool massless {m == 0.0};
    const int hel_after {massless ? st.hel[i1] : HEL_UNSET};
    emit(massless ? PLAN_OP_QGQ_MASSLESS : PLAN_OP_QGQ_MASSIVE,
         i1, i2, cur, static_cast<std::int32_t>(p_fermion), imag_coupling,
         cur, hel_after, static_cast<std::int32_t>(p_fermion), legs_ok);
  }

  // evaluate_fzf_vertex: never vetoed; hel <- h1; ptcl <- p.
  void emit_fzf(int i1, int i2, int cur, Ptcl_num p, bool legs_ok)
  {
    // Bake the (h1- and p-dependent) EW coupling into the op so the device
    // never reads the smprops views. Values are computed with the same
    // formulas as evaluate_fzf_vertex on the host mirrors (bitwise identical).
    const int h1 = st.hel[i1];
    const double p_charge {smprops.hcharge(std::abs(p))};
    const double weak_isospin {p_charge < 0.0 ? -0.5 : 0.5};
    C coupling;
    if ((p > 0) ^ (h1 == HEL_MINUS)) // right-handed current
      coupling = -C(0.0, 1.0) * p_charge * smprops.H_EW_COUPLINGS[8];
    else {
      coupling = C(0.0, 1.0) * (p_charge * smprops.H_EW_COUPLINGS[9] +
                                weak_isospin * smprops.H_EW_COUPLINGS[10]);
    }
    emit(PLAN_OP_FZF, i1, i2, cur, static_cast<std::int32_t>(p),
         coupling.real(), cur,
         st.hel[i1], static_cast<std::int32_t>(p), legs_ok, coupling.imag());
  }

  // evaluate_fwf_vertex: right-handed currents veto (no writes at all).
  void emit_fwf(int i1, int i2, int cur, Ptcl_num p, bool legs_ok)
  {
    const int h1 = st.hel[i1];
    if ((p > 0) ^ (h1 == HEL_MINUS))
      return; // right-handed veto: zero writes, zero state change
    const C coupling {C(0.0, 1.0) * smprops.H_EW_COUPLINGS[11]};
    emit(PLAN_OP_FWF, i1, i2, cur, static_cast<std::int32_t>(p),
         coupling.real(), cur,
         h1, static_cast<std::int32_t>(su2_partner(p)), legs_ok,
         coupling.imag());
  }

  // evaluate_ffw_vertex: veto when h1 == h2 || h1 == plus (ptcl <- NO_PTCL).
  void emit_ffw(int i1, int i2, int cur, bool legs_ok, std::int32_t ptcl_after)
  {
    const int h1 = st.hel[i1], h2 = st.hel[i2];
    if (h1 == h2 || h1 == HEL_PLUS) {
      // Reference evaluate_ffv_vertex (d_W branch) unconditionally overwrites
      // internal_ptcl with the signed W after evaluate_ffw_vertex returns,
      // even when the vertex vetoes. Reproduce the net state.
      set_state(cur, PLAN_SKIP, ptcl_after);
      return;
    }
    const C coupling {-1.0 * smprops.H_EW_COUPLINGS[11]};
    emit(PLAN_OP_FFW, i1, i2, cur, 0, coupling.real(), cur, HEL_UNSET,
         ptcl_after, legs_ok, coupling.imag());
  }

  // evaluate_ffz_vertex: caller guarantees h1 != h2 when calling this.
  // hel <- unset (ffv_vertex_kernel), ptcl <- caller-provided value.
  void emit_ffz(int i1, int i2, int cur, int variant,
                std::int32_t ptcl_after, bool legs_ok)
  {
    const int h1 = st.hel[i1];
    const double charge {variant == 0 ? -1.0 : 0.0};
    const double iso {variant == 0 ? -0.5 : 0.5};
    C coupling;
    if (h1 == HEL_PLUS)
      coupling = C(1.0, 0.0) * charge * smprops.H_EW_COUPLINGS[8];
    else
      coupling = -C(1.0, 0.0) * (charge * smprops.H_EW_COUPLINGS[9] +
                                 iso * smprops.H_EW_COUPLINGS[10]);
    emit(PLAN_OP_FFZ, i1, i2, cur, variant, coupling.real(), cur, HEL_UNSET,
         ptcl_after, legs_ok, coupling.imag());
  }

  // evaluate_massless/massive_ffv_vertex (massless has an h1==h2 veto).
  void emit_ffv(int i1, int i2, int cur, Ptcl_num p3, bool legs_ok)
  {
    const double m {smprops.hmass(st.ptcl[i1])};
    const int h1 = st.hel[i1], h2 = st.hel[i2];
    if (m == 0.0) {
      if (h1 == h2) {
        // massless_ffv wrapper veto: ptcl <- NO_PTCL, hel untouched.
        set_state(cur, PLAN_SKIP, static_cast<std::int32_t>(NO_PTCL));
        return;
      }
      emit(PLAN_OP_FFV_MASSLESS, i1, i2, cur, static_cast<std::int32_t>(p3),
           0.0, cur, HEL_UNSET, static_cast<std::int32_t>(p3), legs_ok);
      return;
    }
    emit(PLAN_OP_FFV_MASSIVE, i1, i2, cur, static_cast<std::int32_t>(p3),
         0.0, cur, HEL_UNSET, static_cast<std::int32_t>(p3), legs_ok);
  }

  // ---- 3-point dispatch (mirror of evaluate_3_vertex) ----
  void do_3_vertex(int idx1, int idx2, int cur)
  {
    const Ptcl_num p1 {st.ptcl[idx1]};
    const Ptcl_num p2 {st.ptcl[idx2]};
    const bool legs_ok = st.nonzero[idx1] && st.nonzero[idx2];

    if (p1 == GLUON && p2 == GLUON) {
      emit_ggg(idx1, idx2, cur, legs_ok);
      return;
    }

    const bool fvf_cond =
        ((p1 == GLUON && is_quark(p2)) ||
         (p2 == GLUON && is_quark(p1)) ||
         (is_neutral_ew_gauge_boson(p1) && is_fermion(p2)) ||
         (is_neutral_ew_gauge_boson(p2) && is_fermion(p1)) ||
         (((std::abs(p2) == W && is_fermion(p1)) ||
            (std::abs(p1) == W && is_fermion(p2))) &&
          ((smprops.hcharge(p1) < 0) ^ (smprops.hcharge(p2) < 0))));

    if (fvf_cond) {
      apply_fvf_vertex(idx1, idx2, cur, p1, p2, legs_ok);
      return;
    }

    const bool ffv_cond =
        ((p1 > 0 && p1 == -p2) ||
         (is_lepton(p1) && su2_partner(p1) == antiparticle(p2)));
    if (ffv_cond)
      apply_ffv_vertex(idx1, idx2, cur, p1, p2, legs_ok);
    // else: no vertex fires; slot untouched.
  }

  // Mirror of evaluate_fvf_vertex (fermion-boson scattering).
  void apply_fvf_vertex(int i1, int i2, int cur, Ptcl_num p1, Ptcl_num p2,
                        bool legs_ok)
  {
    double coupling {1.0};
    bool should_swap = false;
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
      std::swap(i1, i2);
      std::swap(p1, p2);
    }

    if (p2 == PHOTON_AND_Z) {
      // Z part (evaluate_fzf_vertex: fires unconditionally).
      emit_fzf(i1, i2, cur, p1, legs_ok);
      // Photon part via the auxiliary current (massless qgq; fires
      // unconditionally too).  Sets the same hel/ptcl as the fzf step, so
      // when it is pruned the state is already correct.
      const double c_photon {coupling * smprops.hcharge(std::abs(p1))};
      if (aux_idx < 0) { missing_aux = true; return; }
      if (legs_ok && st.nonzero[aux_idx])
        out.op(PLAN_OP_QGQ_MASSLESS, i1, aux_idx, cur,
               static_cast<std::int32_t>(p1), c_photon, 0.0,
               st.hel[i1], static_cast<std::int32_t>(p1));
      return;
    }

    if (p2 == Z) {
      emit_fzf(i1, i2, cur, p1, legs_ok);
      return;
    }

    if (std::abs(p2) == W) {
      emit_fwf(i1, i2, cur, p1, legs_ok);
      return;
    }

    if (p2 == PHOTON)
      coupling *= smprops.hcharge(std::abs(p1));

    emit_qgq(i1, i2, cur, p1, coupling, legs_ok);
  }

  // Mirror of evaluate_ffv_vertex (fermion pair -> boson).
  void apply_ffv_vertex(int i1, int i2, int cur, Ptcl_num p1, Ptcl_num p2,
                        bool legs_ok)
  {
    const int h1 = st.hel[i1], h2 = st.hel[i2];

    Ptcl_num p3 {NO_PTCL};
    if (is_quark(p1))
      p3 = GLUON;
    else if (is_neutrino(p1) && is_neutrino(p2))
      p3 = Z;
    else if (is_neutrino(p1) || is_neutrino(p2))
      p3 = W;
    else
      p3 = active_nGB;

    if (p3 == PHOTON_AND_Z) {
      if (h1 == h2) {
        // ffz veto via evaluate_ffv_vertex -> ptcl <- NO_PTCL, nothing else.
        set_state(cur, PLAN_SKIP, static_cast<std::int32_t>(NO_PTCL));
        return;
      }
      // Z part into cur (ffz; ptcl <- PHOTON_AND_Z from the outer branch),
      // photon part into the auxiliary slot, then aux carries the Z-slot
      // propagator.
      emit_ffz(i1, i2, cur, /*variant=*/0,
               static_cast<std::int32_t>(PHOTON_AND_Z), legs_ok);
      if (aux_idx < 0) { missing_aux = true; return; }
      if (legs_ok) {
        out.op(PLAN_OP_FFV_MASSLESS, i1, i2, aux_idx,
               static_cast<std::int32_t>(PHOTON), 0.0, 0.0,
               HEL_UNSET, static_cast<std::int32_t>(PHOTON));
        st.hel[aux_idx] = HEL_UNSET;
        st.ptcl[aux_idx] = PHOTON;
        st.nonzero[aux_idx] = 1;
      } else {
        // ffv wrapper still fires (h1 != h2): hel <- unset, ptcl <- PHOTON
        set_state(aux_idx, HEL_UNSET, static_cast<std::int32_t>(PHOTON));
      }
      // The reference applies the aux-propagator unconditionally here
      // (bosonic propagator on the auxiliary photon slot).  Reproduce it
      // unconditionally: for a zero aux current it is a no-op (0 * prop),
      // for a nonzero aux current (e.g. set by an earlier vertex) it rescales
      // the current exactly as the reference kernel does.
      out.op(PLAN_OP_AUX_PROP, cur, aux_idx, 0, 0, 0.0, 0.0,
             PLAN_SKIP, PLAN_SKIP);
      return;
    }

    if (p3 == Z) {
      const int variant {is_neutrino(p1) ? 1 : 0};
      if (h1 != h2)
        emit_ffz(i1, i2, cur, variant, static_cast<std::int32_t>(Z), legs_ok);
      else
        set_state(cur, PLAN_SKIP, static_cast<std::int32_t>(Z));
      return;
    }

    if (p3 == W) {
      const double charge {smprops.hcharge(p1) + smprops.hcharge(p2)};
      const std::int32_t ptcl_after {charge > 0.0
          ? static_cast<std::int32_t>(W)
          : static_cast<std::int32_t>(-W)};
      emit_ffw(i1, i2, cur, legs_ok, ptcl_after);
      return;
    }

    emit_ffv(i1, i2, cur, p3, legs_ok);
  }

  // ---- top-level loop nest (mirror of perform_kernel) ----
  void run(const std::vector<Ptcl_num>& ext_ptcl,
           const std::vector<int>& perm, int perm_offset, int perm_size,
           int hel_conf)
  {
    init(ext_ptcl, perm, perm_offset, perm_size, hel_conf);

    for (int m {1}; m < n_ptcl; ++m) {
      for (int k {0}; k < n_ptcl - m - 1; ++k) {
        if (is_readonly(m, k, n_ptcl, min_row, min_column))
          continue;
        const int cur {index_of(k, k + m, n_ptcl)};
        for (int i1 {k}; i1 < k + m; ++i1) {
          const int idx1 {index_of(k, i1, n_ptcl)};
          const int idx2 {index_of(i1 + 1, k + m, n_ptcl)};
          do_3_vertex(idx1, idx2, cur);
          // 4-gluon vertex
          if (st.ptcl[idx1] == GLUON) {
            for (int i2 {i1 + 1}; i2 < k + m; ++i2) {
              const int ia {index_of(i1 + 1, i2, n_ptcl)};
              const int ib {index_of(i2 + 1, k + m, n_ptcl)};
              if (st.ptcl[ia] == GLUON && st.ptcl[ib] == GLUON) {
                const bool legs_ok {st.nonzero[idx1] && st.nonzero[ia] &&
                                    st.nonzero[ib]};
                emit_gggg(idx1, ia, ib, cur, legs_ok);
              }
            }
          }
        }
        if (m < n_ptcl - 2 && st.ptcl[cur] != NO_PTCL && st.nonzero[cur]) {
          Ptcl_num p = st.ptcl[cur];
          if (p == PHOTON_AND_Z)
            p = Z; // as in evaluate_propagator (Z part only)
          // Bake complex mass^2 = m^2 - i*m*width into the op; the device
          // reads it straight from the plan instead of the smprops views.
          // A zero m^2 (and zero width) means massless; masses/widths are
          // identical on host and device (mirror copies), so bitwise equal.
          const double pm {smprops.hmass(p)};
          const double pw {pm == 0.0 ? 0.0 : smprops.hwidth(p)};
          out.op(PLAN_OP_PROP, cur, 0, 0, static_cast<std::int32_t>(p),
                 pm * pm, -pm * pw,
                 PLAN_SKIP, PLAN_SKIP);
        }
      }
    }
  }
};

} // namespace


Recursion_plan_store::~Recursion_plan_store() {
  if (ops) sycl::free(ops, pepper::sycl_engine::queue());
  if (constants) sycl::free(constants, pepper::sycl_engine::queue());
  if (offsets) sycl::free(offsets, pepper::sycl_engine::queue());
  if (mom_mask) sycl::free(mom_mask, pepper::sycl_engine::queue());
  if (cur_mask) sycl::free(cur_mask, pepper::sycl_engine::queue());
}

const Recursion_plan_store*
recursion_plan_build(const std::vector<Ptcl_num>& ext_ptcl,
                     int n_ptcl,
                     int n_internal_states,
                     int n_perm,
                     const std::vector<int>& perm_flat,
                     int perm_size,
                     Ptcl_num active_neutral_gauge_boson,
                     int min_row, int min_column)
{
  if (n_ptcl < 2 || n_ptcl > 10 || n_internal_states <= 0 ||
      ext_ptcl.size() != static_cast<std::size_t>(n_ptcl))
    return nullptr;
  const std::int64_t n_hel = std::int64_t{1} << n_ptcl;
  if (n_hel * n_perm > (std::int64_t{1} << 17))
    return nullptr; // fall back to the reference kernel

  const bool has_aux = (n_internal_states == n_ptcl * (n_ptcl - 1) / 2 + 1);
  const int aux_idx = has_aux ? n_internal_states - 1 : -1;

  // Memoise the last lookup: fused_prepare_perform_update calls this once per
  // permutation per batch, and the (ext_ptcl, perm) pair is constant across a
  // call sequence, so avoid rebuilding the key string every time.
  static const Recursion_plan_store* memo_store {nullptr};
  static bool memo_valid {false};
  static std::vector<Ptcl_num> memo_ext;
  static std::vector<int> memo_perm;
  static int memo_n_perm {-1}, memo_ngb {0}, memo_min_row {0}, memo_min_col {0},
    memo_n_internal {0};
  if (memo_valid && ext_ptcl == memo_ext && perm_flat == memo_perm &&
      n_perm == memo_n_perm && static_cast<int>(active_neutral_gauge_boson) == memo_ngb &&
      min_row == memo_min_row && min_column == memo_min_col &&
      n_internal_states == memo_n_internal)
    return memo_store;

  static std::map<std::string, std::unique_ptr<Recursion_plan_store>> cache;
  std::string key;
  key.reserve(128 + perm_flat.size() * 4);
  for (auto p : ext_ptcl) {
    key += std::to_string(p);
    key += ',';
  }
  key += "|";
  for (auto p : perm_flat) {
    key += std::to_string(p);
    key += ',';
  }
  key += "|" + std::to_string(static_cast<int>(active_neutral_gauge_boson)) +
         "|" + std::to_string(min_row) + "," + std::to_string(min_column) +
         "|" + std::to_string(n_internal_states);

  auto it = cache.find(key);
  if (it != cache.end()) {
    // it->second may be nullptr: a memoized negative (plan cannot be built,
    // e.g. missing auxiliary photon slot). Fall back to the reference kernel
    // without rebuilding.
    memo_store = it->second.get();
    memo_valid = true;
    memo_ext = ext_ptcl;
    memo_perm = perm_flat;
    memo_n_perm = n_perm;
    memo_ngb = static_cast<int>(active_neutral_gauge_boson);
    memo_min_row = min_row;
    memo_min_col = min_column;
    memo_n_internal = n_internal_states;
    return memo_store;
  }

  auto store = std::make_unique<Recursion_plan_store>();
  store->n_hel_conf = static_cast<int>(n_hel);
  store->n_perm = n_perm;

  std::vector<Plan_op> flat;
  std::vector<std::int32_t> offsets;
  offsets.reserve(static_cast<std::size_t>(n_perm) * n_hel + 1);
  const sm_properties& smprops = sm_properties::getInstance();

  for (int perm_idx {0}; perm_idx < n_perm; ++perm_idx) {
    for (std::int64_t hc {0}; hc < n_hel; ++hc) {
      Plan_builder builder{n_ptcl, n_internal_states, aux_idx, min_row,
                           min_column, active_neutral_gauge_boson, smprops};
      builder.run(ext_ptcl, perm_flat, perm_idx * perm_size, perm_size,
                  static_cast<int>(hc));
      if (builder.missing_aux) {
        // The plan would need an auxiliary photon slot that does not exist in
        // this configuration (n_lepton_pairs == 0).  The reference kernel is
        // perfectly well-defined there, so fall back to it rather than emit
        // out-of-bounds slot references.  Memoize the negative result so we
        // do not rebuild the (potentially large) plan on every call.
        cache.emplace(key, std::unique_ptr<Recursion_plan_store>(nullptr));
        memo_store = nullptr;
        memo_valid = true;
        memo_ext = ext_ptcl;
        memo_perm = perm_flat;
        memo_n_perm = n_perm;
        memo_ngb = static_cast<int>(active_neutral_gauge_boson);
        memo_min_row = min_row;
        memo_min_col = min_column;
        memo_n_internal = n_internal_states;
        return nullptr;
      }
      offsets.push_back(static_cast<std::int32_t>(flat.size()));
      flat.insert(flat.end(), builder.out.ops.begin(), builder.out.ops.end());
    }
  }
  offsets.push_back(static_cast<std::int32_t>(flat.size()));

  // Per-permutation momentum-slot mask: bit s set <=> internal momentum slot
  // s is read by at least one op (transitively closed over the sum inputs, so
  // any slot needed to *compute* a needed slot is also marked).
  const int n_internal = n_internal_states;
  std::vector<std::pair<int, int>> sum_inputs(n_internal, {-1, -1});
  {
    int from2 {1}, to {n_ptcl - 1};
    for (int diag {0}; diag < n_ptcl - 2; ++diag) {
      for (int from1 {0}; from1 < n_ptcl - 2 - diag; ++from1, ++from2, ++to)
        sum_inputs[to] = {from1, from2};
      ++from2;
    }
  }
  std::vector<std::uint64_t> masks(n_perm, 0);
  std::vector<std::uint64_t> cur_masks(n_perm, 0);
  const bool wide {n_internal > 64};
  for (int p {0}; p < n_perm; ++p) {
    if (wide) { masks[p] = ~std::uint64_t{0}; cur_masks[p] = ~std::uint64_t{0}; continue; }
    std::uint64_t mask {0};
    std::uint64_t cmask {0};
    const std::size_t lo {static_cast<std::size_t>(offsets[static_cast<std::size_t>(p) * n_hel])};
    const std::size_t hi {static_cast<std::size_t>(offsets[(static_cast<std::size_t>(p) + 1) * n_hel])};
    for (std::size_t oi {lo}; oi < hi; ++oi) {
      const Plan_op& o = flat[oi];
      auto mark = [&mask](std::int32_t s) {
        if (s >= 0 && s < 64) mask |= (std::uint64_t{1} << s);
      };
      // Current mask: same op-input slots, but PLAN_OP_AUX_PROP reads the
      // *auxiliary slot's* current (o.b), not o.a's (it only reads o.a's
      // momentum). Vertex ops read the currents of their input slots.
      auto cmark = [&cmask](std::int32_t s) {
        if (s >= 0 && s < 64) cmask |= (std::uint64_t{1} << s);
      };
      switch (o.code) {
        case PLAN_OP_GGG:
        case PLAN_OP_QGQ_MASSLESS:
        case PLAN_OP_QGQ_MASSIVE:
        case PLAN_OP_FFZ:
        case PLAN_OP_FFW:
        case PLAN_OP_FZF:
        case PLAN_OP_FWF:
        case PLAN_OP_FFV_MASSLESS:
        case PLAN_OP_FFV_MASSIVE:
          mark(o.a); mark(o.b); cmark(o.a); cmark(o.b); break;
        case PLAN_OP_GGGG:
          mark(o.a); mark(o.b); mark(o.c); cmark(o.a); cmark(o.b); cmark(o.c); break;
        case PLAN_OP_PROP:
          mark(o.a); cmark(o.a); break;
        case PLAN_OP_AUX_PROP:
          mark(o.a); cmark(o.b); break;
        default: break;
      }
    }
    // Transitive closure: if a slot is needed, its sum inputs are needed.
    for (int to {n_internal - 1}; to >= n_ptcl - 1; --to) {
      if ((mask >> to) & 1ull) {
        const auto& in {sum_inputs[to]};
        if (in.first >= 0) mask |= (std::uint64_t{1} << in.first);
        if (in.second >= 0) mask |= (std::uint64_t{1} << in.second);
      }
    }
    masks[p] = mask;
    cur_masks[p] = cmask;
  }
  // Build the compact device op stream and its exact (bit-preserving)
  // constant pool. If any operand is not representable, leave ops == nullptr
  // so the caller falls back to the reference recursion.
  std::vector<Plan_op_packed> packed_ops;
  std::vector<Plan_constant> constants;
  bool pack_ok {n_internal <= 128 && flat.size() < (std::size_t{1} << 21)};
  if (pack_ok) {
    packed_ops.reserve(flat.size());
    constants.push_back(Plan_constant{0.0, 0.0});
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint32_t> constant_ids;
    constant_ids.emplace(
        std::make_pair(plan_double_bits(0.0), plan_double_bits(0.0)), 0);
    for (const Plan_op& o : flat) {
      std::uint32_t constant_index {0};
      if (plan_op_uses_constants(o.code)) {
        const auto key = std::make_pair(plan_double_bits(o.e), plan_double_bits(o.f));
        auto it = constant_ids.find(key);
        if (it == constant_ids.end()) {
          constant_index = static_cast<std::uint32_t>(constants.size());
          constant_ids.emplace(key, constant_index);
          constants.push_back(Plan_constant{o.e, o.f});
        } else {
          constant_index = it->second;
        }
      }
      Plan_op_packed packed;
      if (!pack_plan_op(o, constant_index, packed)) {
        pack_ok = false;
        break;
      }
      packed_ops.push_back(packed);
    }
  }

  {
    auto& q = pepper::sycl_engine::queue();
    if (!masks.empty()) {
      store->mom_mask = sycl::malloc_device<std::uint64_t>(masks.size(), q);
      store->n_mom_mask = masks.size();
      q.memcpy(store->mom_mask, masks.data(), masks.size() * sizeof(std::uint64_t)).wait();
    }
    if (!cur_masks.empty()) {
      store->cur_mask = sycl::malloc_device<std::uint64_t>(cur_masks.size(), q);
      store->n_cur_mask = cur_masks.size();
      q.memcpy(store->cur_mask, cur_masks.data(), cur_masks.size() * sizeof(std::uint64_t)).wait();
    }
    if (pack_ok && !packed_ops.empty()) {
      store->ops = sycl::malloc_device<Plan_op_packed>(packed_ops.size(), q);
      store->n_ops = packed_ops.size();
      q.memcpy(store->ops, packed_ops.data(),
               packed_ops.size() * sizeof(Plan_op_packed)).wait();
      store->constants =
          sycl::malloc_device<Plan_constant>(constants.size(), q);
      store->n_constants = constants.size();
      q.memcpy(store->constants, constants.data(),
               constants.size() * sizeof(Plan_constant)).wait();
    }
    if (!offsets.empty()) {
      store->offsets = sycl::malloc_device<std::int32_t>(offsets.size(), q);
      store->n_offsets = offsets.size();
      q.memcpy(store->offsets, offsets.data(), offsets.size() * sizeof(std::int32_t)).wait();
    }
  }
  store->valid = true;

  Recursion_plan_store* raw = store.get();
  cache.emplace(std::move(key), std::move(store));
  memo_store = raw;
  memo_valid = true;
  memo_ext = ext_ptcl;
  memo_perm = perm_flat;
  memo_n_perm = n_perm;
  memo_ngb = static_cast<int>(active_neutral_gauge_boson);
  memo_min_row = min_row;
  memo_min_col = min_column;
  memo_n_internal = n_internal_states;
  return raw;
}
