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
#include "../scale_setter.h"
#include "../sm.h"
#include "../vec4.h"
#include "../cvec4.h"
#include "../weyl.h"
#include "sycl_scale_setter.h"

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

// Fused sampled-helicity draw + scale evaluation + external-state construction.
// One work-group owns a small tile of a HELICITY_BLOCK_SIZE-event block: lane
// 0 performs the exact same ordered prefix scan as set_random_helicities and
// publishes the selected configuration through SLM; after a work-group
// barrier all lanes build the (event,particle) currents.  The lane that owns
// particle 0 of an event also evaluates the selected scale prescription.  The
// external-state arithmetic, helicity mapping, scale formulas, zero-weight
// tests and output layouts are identical to the three separate native kernels
// this replaces.  Tiles are divisors of the helicity block and sized so the
// (event,particle) map fills one 64-lane work-group, preserving the occupancy
// of the standalone 2-D external-state launch.  The tile is mapped as a 2-D
// nd-range, with the event index on dimension 0, so the hot body does not need
// runtime integer div/mod to recover (event,particle) from a linear lane id.
inline void sampled_helicity_scale_external_state_fused(
    const double* r, std::size_t batch_size, int r_hel_col,
    const double* hel_selection_weights, int n_active_helicities,
    const int* active_hels, int* hel_conf_idx, int* active_hel_conf_idx,
    int n_helicity_blocks, int hel_block_size,
    const double* e, const double* px, const double* py, const double* pz,
    std::size_t p_s0, std::size_t p_s1, const int* ptcl,
    const double* masses, int n_ptcl, C* c0, C* c1, C* c2, C* c3,
    std::size_t c_s0, std::size_t c_s1, Scale_fusion_kind scale_kind,
    const double* w, double* mu2, double fixed_mu2)
{
  if (batch_size == 0 || n_ptcl <= 0)
    return;
  if (n_helicity_blocks <= 0)
    n_helicity_blocks = 1;
  if (hel_block_size <= 0)
    hel_block_size = 32;
  constexpr std::size_t kWorkGroup = 64;
  // Pick the largest divisor of the helicity block that keeps one
  // (event,particle) item per lane.  For ppeejjj (n_ptcl=7) this is 8 events,
  // i.e. four independent 64-lane work-groups per 32-event helicity block.
  int tile_events = 1;
  for (int t = hel_block_size; t >= 1; --t) {
    if (hel_block_size % t == 0 &&
        static_cast<std::size_t>(t) *
                static_cast<std::size_t>(n_ptcl) <=
            kWorkGroup) {
      tile_events = t;
      break;
    }
  }
  const std::size_t n_tiles =
      (batch_size + static_cast<std::size_t>(tile_events) - 1) /
      static_cast<std::size_t>(tile_events);
  // Dimension 0 is the event within a tile, dimension 1 the particle.  The
  // tile_events search above guarantees local_p >= n_ptcl except for the
  // n_ptcl > 64 fallback, whose particle loop simply strides by local_p.
  const int local_p = static_cast<int>(kWorkGroup) / tile_events;
  fence();
  auto& q = queue();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> selected_conf(sycl::range<1>(1), h);
    h.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(n_tiles * static_cast<std::size_t>(tile_events),
                           static_cast<std::size_t>(local_p)),
            sycl::range<2>(static_cast<std::size_t>(tile_events),
                           static_cast<std::size_t>(local_p))),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
          const int tile = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_linear_id());
          const int first_event = tile * tile_events;
          if (first_event >= static_cast<int>(batch_size))
            return;
          const int block = first_event / hel_block_size;
          const bool block_owner = (first_event % hel_block_size) == 0;
          const int safe_block =
              block < n_helicity_blocks ? block : n_helicity_blocks - 1;

          // Same first-match scan as set_random_helicities.  Every tile
          // resolves its block's configuration independently; only the first
          // tile of a block writes the global arrays, so there is no
          // cross-work-group race.  On the no-match path the previous global
          // configuration is retained exactly as before.
          if (tid == 0) {
            int conf = hel_conf_idx[safe_block];
            double sum = 0.0;
            int active = -1;
            const double r_h =
                r[static_cast<std::size_t>(r_hel_col) * batch_size +
                  static_cast<std::size_t>(safe_block)];
            for (int k = 0; k < n_active_helicities; ++k) {
              sum += hel_selection_weights[k];
              if (r_h < sum) {
                active = k;
                break;
              }
            }
            if (active >= 0) {
              conf = active_hels[active];
              if (block_owner) {
                hel_conf_idx[safe_block] = conf;
                active_hel_conf_idx[safe_block] = active;
              }
            }
            selected_conf[0] = conf;
          }
          it.barrier(sycl::access::fence_space::local_space);
          const int conf = selected_conf[0];

          const int i = first_event + static_cast<int>(it.get_local_id(0));
          for (int p = static_cast<int>(it.get_local_id(1)); p < n_ptcl;
               p += local_p) {
            // All lanes reached the barrier above; only the stores/scale for
            // the valid (event,particle) pairs of a partial final tile are
            // skipped here.
            if (i >= static_cast<int>(batch_size))
              break;
            const int pt {ptcl[p]};
            const Helicity physics_helicity = calculate_helicity(conf, p);
            const std::size_t po =
                static_cast<std::size_t>(i) * p_s0 +
                static_cast<std::size_t>(p) * p_s1;
            const Vec4 pv {e[po], px[po], py[po], pz[po]};
            const std::size_t off =
                static_cast<std::size_t>(i) * c_s0 +
                static_cast<std::size_t>(p) * c_s1;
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

            // One lane per event computes the scale.  This is independent of
            // the current stores above, so no second barrier is required.
            if (p == 0) {
              if (scale_kind == Scale_fusion_kind::fixed) {
                mu2[i] = fixed_mu2;
              }
              else if (w[i] != 0.0) {
                if (scale_kind == Scale_fusion_kind::htp2 ||
                    scale_kind == Scale_fusion_kind::htp2_half) {
                  const double h_tp = detail_scale_setter::htp_from(
                      e, p_s0, p_s1, px, p_s0, p_s1, py, p_s0, p_s1,
                      pz, p_s0, p_s1, ptcl, i, n_ptcl);
                  mu2[i] = scale_kind == Scale_fusion_kind::htp2_half
                               ? (h_tp * h_tp) / 2.0
                               : h_tp * h_tp;
                }
                else if (scale_kind == Scale_fusion_kind::ht2_2_half) {
                  double h_tp {0.0};
                  for (int pp {2}; pp < n_ptcl; ++pp) {
                    if (detail_scale_setter::is_quark_dev(pp) ||
                        pp == detail_scale_setter::GLUON_DEV) {
                      const double ppx {
                          px[static_cast<std::size_t>(i) * p_s0 +
                             static_cast<std::size_t>(pp) * p_s1]};
                      const double ppy {
                          py[static_cast<std::size_t>(i) * p_s0 +
                             static_cast<std::size_t>(pp) * p_s1]};
                      h_tp += sycl::sqrt(ppx * ppx + ppy * ppy);
                    }
                  }
                  mu2[i] = h_tp * h_tp / 2.0;
                }
                else if (scale_kind == Scale_fusion_kind::htm2_2_half) {
                  double h_tm {0.0};
                  for (int pp {2}; pp < n_ptcl; ++pp) {
                    const double pe {
                        e[static_cast<std::size_t>(i) * p_s0 +
                          static_cast<std::size_t>(pp) * p_s1]};
                    const double pzv {
                        pz[static_cast<std::size_t>(i) * p_s0 +
                           static_cast<std::size_t>(pp) * p_s1]};
                    h_tm += sycl::sqrt((pe + pzv) * (pe - pzv));
                  }
                  mu2[i] = h_tm * h_tm / 2.0;
                }
              }
            }
          }
        });
  });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
