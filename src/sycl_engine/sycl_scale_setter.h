#pragma once

// Native SYCL replacements for the scale_setter_kernel.h Kokkos kernels
// including the trivial fixed_scale_setter (default mu2 = m_Z^2 path).
// The arithmetic follows the Kokkos originals operation-for-operation so
// results are bitwise-identical. Launched on the shared in-order
// pepper::sycl_engine::queue().

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

namespace detail_scale_setter {

constexpr int ELECTRON_DEV {11};
constexpr int TAU_NEUTRINO_DEV {16};
constexpr int DOWN_QUARK_DEV {1};
constexpr int TOP_QUARK_DEV {6};
constexpr int GLUON_DEV {21};

inline bool is_lepton_dev(int p)
{
  const int a = p < 0 ? -p : p;
  return a >= ELECTRON_DEV && a <= TAU_NEUTRINO_DEV;
}

inline bool is_quark_dev(int p)
{
  const int a = p < 0 ? -p : p;
  return a >= DOWN_QUARK_DEV && a <= TOP_QUARK_DEV;
}

// Sum of p_perp over the final state (p >= 2), using H_Tp prescription:
// leptons are combined into a total 4-momentum whose m_perp is added once.
inline double htp_from(const double* e, std::size_t e0, std::size_t e1,
                       const double* px, std::size_t x0, std::size_t x1,
                       const double* py, std::size_t y0, std::size_t y1,
                       const double* pz, std::size_t z0, std::size_t z1,
                       const int* ptcl,
                       std::size_t i, int n_ptcl)
{
  double h_tp {0.0};
  double vE {0.0}, vpx {0.0}, vpy {0.0}, vpz {0.0};
  for (int p {2}; p < n_ptcl; ++p) {
    const std::size_t pe {i * e0 + static_cast<std::size_t>(p) * e1};
    const std::size_t ix {i * x0 + static_cast<std::size_t>(p) * x1};
    const std::size_t iz {i * z0 + static_cast<std::size_t>(p) * z1};
    if (is_lepton_dev(ptcl[p])) {
      vE += e[pe];
      vpx += px[ix];
      vpy += py[i * y0 + static_cast<std::size_t>(p) * y1];
      vpz += pz[iz];
    } else {
      const double ppx {px[ix]};
      const double ppy {py[i * y0 + static_cast<std::size_t>(p) * y1]};
      h_tp += sycl::sqrt(ppx * ppx + ppy * ppy);
    }
  }
  // Vec4::m_perp() == sqrt(p_plus * p_minus) with p_plus = E + pz
  h_tp += sycl::sqrt((vE + vpz) * (vE - vpz));
  return h_tp;
}

} // namespace detail_scale_setter

// H_T^2 (pT of the visible system, leptons combined), scale = h_tp^2.
// If `halve` is true the result is h_tp^2 / 2 (Htp2_2).
inline void htp_scale_setter(const double* e, std::size_t e0, std::size_t e1,
                             const double* px, std::size_t x0, std::size_t x1,
                             const double* py, std::size_t y0, std::size_t y1,
                             const double* pz, std::size_t z0, std::size_t z1,
                             const int* ptcl, const double* w, double* mu2,
                             int n_ptcl, std::size_t batch_size, bool halve)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0)
      return;
    const double h_tp = detail_scale_setter::htp_from(e, e0, e1,
                                                      px, x0, x1,
                                                      py, y0, y1,
                                                      pz, z0, z1,
                                                      ptcl, i, n_ptcl);
    mu2[i] = halve ? (h_tp * h_tp) / 2.0 : h_tp * h_tp;
  });
  fence();
}

// H_T^2/2 with H_T defined over the quarks+gluons only, i.e. the
// ht2_2_scale_setter_kernel. NOTE: the Kokkos original tests is_quark() and
// p == GLUON on the loop *index* p (not ptcl[p]); this is preserved verbatim
// for bitwise compatibility with stock Pepper.
inline void ht2_2_scale_setter(const double* px, std::size_t x0, std::size_t x1,
                               const double* py, std::size_t y0, std::size_t y1,
                               const double* w, double* mu2,
                               int n_ptcl, std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0)
      return;
    double h_tp {0.0};
    for (int p {2}; p < n_ptcl; ++p) {
      if (detail_scale_setter::is_quark_dev(p) || p == detail_scale_setter::GLUON_DEV) {
        const double ppx {px[i * x0 + static_cast<std::size_t>(p) * x1]};
        const double ppy {py[i * y0 + static_cast<std::size_t>(p) * y1]};
        h_tp += sycl::sqrt(ppx * ppx + ppy * ppy);
      }
    }
    mu2[i] = h_tp * h_tp / 2.0;
  });
  fence();
}

// H_{T,M}^2/2: sum of m_perp over the whole final state.
inline void htm2_2_scale_setter(const double* e, std::size_t e0, std::size_t e1,
                                const double* px, std::size_t x0, std::size_t x1,
                                const double* py, std::size_t y0, std::size_t y1,
                                const double* pz, std::size_t z0, std::size_t z1,
                                const double* w, double* mu2,
                                int n_ptcl, std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0)
      return;
    double h_tm {0.0};
    for (int p {2}; p < n_ptcl; ++p) {
      const double pe {e[i * e0 + static_cast<std::size_t>(p) * e1]};
      const double pzv {pz[i * z0 + static_cast<std::size_t>(p) * z1]};
      h_tm += sycl::sqrt((pe + pzv) * (pe - pzv));
    }
    mu2[i] = h_tm * h_tm / 2.0;
  });
  fence();
}


// Fixed mu2: mu2[i] = mu2_val for every event (including w == 0 events),
// mirroring fixed_scale_setter_kernel exactly. This is the default
// (mu2 = m_Z^2) configuration and was previously the only remaining
// unconditional Kokkos RUN_KERNEL in the per-batch scale-setter path.
inline void fixed_scale_setter(double* mu2, std::size_t batch_size,
                               double mu2_val)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on the shared in-order queue
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    mu2[i] = mu2_val;
  });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
