#pragma once

// Native SYCL fused replacement for the per-particle
// construct_external_state_kernel launches. The original code launches one
// Kokkos kernel per external particle (n_ptcl launches per call, ~30k launches
// per run); this version issues a single launch in which every work-item loops
// over all particles. The arithmetic is identical to the original kernel
// (same builder functions, same order of operations), so results are
// bitwise-identical.

#include "sycl_context.h"

#include "../external_state_builders.h"
#include "../helicity.h"
#include "../math.h"
#include "../sm.h"
#include "../vec4.h"
#include "../cvec4.h"
#include "../weyl.h"

#include <cstddef>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

// Fused version of Helicity_configurations::construct_external_state for the
// common case where no fixed polarisation vector is being used.
//
// e/px/py/pz: raw pointers to the device momentum views (LayoutLeft:
//   element (i, p) at i * p_s0 + p * p_s1).
// ptcl: device array of Ptcl_num (length n_ptcl).
// masses: device array indexed by std::abs(ptcl) (sm_properties::MASSES).
// hel_conf_idx: device array of packed helicity configurations, one entry per
//   block of HELICITY_BLOCK_SIZE events.
// storage_helicity: the Helicity argument passed by the caller, as int
//   (-1 = unset -> resolve per event block; 0 = minus; 1 = plus).
// c0..c3: raw pointers to the device current views (LayoutLeft); element
//   (i, col) at i * c_s0 + col * c_s1 with col = p + hel_slot * n_ptcl.
inline void construct_external_state_fused(
    const double* e, const double* px, const double* py, const double* pz,
    std::size_t p_s0, std::size_t p_s1, const int* ptcl, const double* masses,
    const int* hel_conf_idx, int n_helicity_blocks, int n_ptcl,
    int batch_size, int hel_block_size, int storage_helicity, C* c0, C* c1,
    C* c2, C* c3, std::size_t c_s0, std::size_t c_s1)
{
  if (batch_size <= 0 || n_ptcl <= 0)
    return;
  const int hel_slot = (storage_helicity + 1) % 2; // matches (int(h)+1) % 2
  const int col_base = hel_slot * n_ptcl;
  if (n_helicity_blocks <= 0)
    n_helicity_blocks = 1; // avoid out-of-bounds; conf value ignored unless resolved
  const bool resolve_helicity =
      (storage_helicity == static_cast<int>(Helicity::unset)) && (hel_conf_idx != nullptr);

  // One work-item per (event, external particle) instead of one work-item
  // looping over all particles.  The event index is the fastest-varying
  // dimension, so a sub-group reads/writes contiguous LayoutLeft momentum and
  // current elements for a fixed particle.  This exposes n_ptcl times more
  // independent work and enough work-groups to occupy the PVC Xe-cores; the
  // per-particle arithmetic and operation order are unchanged.
  const std::size_t total =
      static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n_ptcl);
  constexpr std::size_t kWorkGroup = 64;
  const std::size_t n_groups =
      (total + kWorkGroup - 1) / kWorkGroup;
  queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(n_groups * kWorkGroup),
                        sycl::range<1>(kWorkGroup)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const std::size_t linear = it.get_global_id(0);
        if (linear >= total)
          return;
        const int i = static_cast<int>(
            linear % static_cast<std::size_t>(batch_size));
        const int p = static_cast<int>(
            linear / static_cast<std::size_t>(batch_size));
        int block = i / hel_block_size;
        if (block >= n_helicity_blocks)
          block = n_helicity_blocks - 1;
        const int conf = resolve_helicity ? hel_conf_idx[block] : 0;
        const int pt {ptcl[p]};
        Helicity physics_helicity {static_cast<Helicity>(storage_helicity)};
        if (resolve_helicity) {
          physics_helicity = calculate_helicity(conf, p);
        }
        const Vec4 pv {e[static_cast<std::size_t>(i) * p_s0 +
                         static_cast<std::size_t>(p) * p_s1],
                       px[static_cast<std::size_t>(i) * p_s0 +
                          static_cast<std::size_t>(p) * p_s1],
                       py[static_cast<std::size_t>(i) * p_s0 +
                          static_cast<std::size_t>(p) * p_s1],
                       pz[static_cast<std::size_t>(i) * p_s0 +
                          static_cast<std::size_t>(p) * p_s1]};
        const std::size_t col {static_cast<std::size_t>(p + col_base)};
        const std::size_t off {static_cast<std::size_t>(i) * c_s0 +
                               col * c_s1};
        if (pt == GLUON) {
          const CVec4 j {
              build_massless_polarisation_vector(pv, physics_helicity)};
          c0[off] = j[0];
          c1[off] = j[1];
          c2[off] = j[2];
          c3[off] = j[3];
        }
        else {
          const double mass {masses[std::abs(pt)]};
          if (mass > 0.0) {
            const CVec4 s {
                build_massive_spinor(pv, physics_helicity, pt)};
            c0[off] = s[0];
            c1[off] = s[1];
            c2[off] = s[2];
            c3[off] = s[3];
          }
          else {
            const Weyl s {
                build_massless_spinor(pv, physics_helicity, pt)};
            c0[off] = s[0];
            c1[off] = s[1];
          }
        }
      });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
