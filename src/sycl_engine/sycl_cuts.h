#pragma once

// Native SYCL replacement for cuts_kernel (src/cuts_kernel.h).
// The arithmetic follows the Kokkos original operation-for-operation so
// results are bitwise-identical. Launched on the shared in-order
// pepper::sycl_engine::queue(). LayoutLeft (SYCL default) views:
//   e/px/py/pz: (batch, n_tot) with strides (1, batch)
//   y/phi:      (batch, n_ptcl-2) with strides (1, batch)
//   ptcl:       flat, indexed by particle index

#include "sycl_context.h"

#include <cstddef>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

namespace detail_cuts {
constexpr int DOWN_QUARK_DEV {1};
constexpr int BOTTOM_QUARK_DEV {5};
constexpr int GLUON_DEV {21};
constexpr int ELECTRON_DEV {11};
constexpr int TAU_NEUTRINO_DEV {16};
constexpr double PEPPER_PI_DEV {3.14159265358979323846264338327950288};

inline bool is_massless_quark_dev(int p)
{
  const int a {p < 0 ? -p : p};
  return a >= DOWN_QUARK_DEV && a <= BOTTOM_QUARK_DEV;
}
inline bool is_jet_dev(int p) { return is_massless_quark_dev(p) || p == GLUON_DEV; }
inline bool is_lepton_dev(int p)
{
  const int a {p < 0 ? -p : p};
  return a >= ELECTRON_DEV && a <= TAU_NEUTRINO_DEV;
}
} // namespace detail_cuts

// Applies the rapidity/pT/dR/dilepton-mass cuts. Events with w == 0 are
// skipped; failing events have w set to 0.0 (matching the Kokkos original).
inline void cuts_kernel_native(double* w, double* y, double* phi,
                               const double* e, const double* px,
                               const double* py, const double* pz,
                               const int* ptcl,
                               std::size_t e_s0, std::size_t e_s1,
                               std::size_t y_s0, std::size_t y_s1,
                               int n_ptcl,
                               double pT_min, double y_max, double dR_min,
                               double ll_m2_min, double ll_m2_max, double ll_pT_min,
                               std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(sycl::range<1>(batch_size), [=](sycl::id<1> idx) {
    const std::size_t i = idx[0];
    if (w[i] == 0.0)
      return;

    // (pseudo-)rapidity of jets
    for (int p {2}; p < n_ptcl; ++p) {
      if (!detail_cuts::is_jet_dev(ptcl[p]))
        continue;
      const std::size_t off {i * e_s0 + static_cast<std::size_t>(p) * e_s1};
      const double yv {0.5 * sycl::log((e[off] + pz[off]) / (e[off] - pz[off]))};
      y[i * y_s0 + static_cast<std::size_t>(p - 2) * y_s1] = yv;
      const double ay {yv < 0.0 ? -yv : yv};
      if (ay > y_max) {
        w[i] = 0.0;
        return;
      }
    }

    // transverse momentum of jets + azimuthal angles
    for (int p {2}; p < n_ptcl; ++p) {
      if (!detail_cuts::is_jet_dev(ptcl[p]))
        continue;
      const std::size_t off {i * e_s0 + static_cast<std::size_t>(p) * e_s1};
      const double pxx {px[off]};
      const double pyy {py[off]};
      const double pT {sycl::sqrt(pxx * pxx + pyy * pyy)};
      if (pT < pT_min) {
        w[i] = 0.0;
        return;
      }
      phi[i * y_s0 + static_cast<std::size_t>(p - 2) * y_s1] =
          sycl::atan2(pyy, pxx);
    }

    // dR between jet pairs
    for (int p {2}; p < n_ptcl; ++p) {
      if (!detail_cuts::is_jet_dev(ptcl[p]))
        continue;
      const double y_p {y[i * y_s0 + static_cast<std::size_t>(p - 2) * y_s1]};
      const double phi_p {phi[i * y_s0 + static_cast<std::size_t>(p - 2) * y_s1]};
      for (int q {p + 1}; q < n_ptcl; ++q) {
        if (!detail_cuts::is_jet_dev(ptcl[q]))
          continue;
        const double dy {y_p - y[i * y_s0 + static_cast<std::size_t>(q - 2) * y_s1]};
        double dphi {phi_p - phi[i * y_s0 + static_cast<std::size_t>(q - 2) * y_s1]};
        if (dphi < -detail_cuts::PEPPER_PI_DEV)
          dphi += 2.0 * detail_cuts::PEPPER_PI_DEV;
        else if (dphi > detail_cuts::PEPPER_PI_DEV)
          dphi -= 2.0 * detail_cuts::PEPPER_PI_DEV;
        const double dR {sycl::sqrt(dy * dy + dphi * dphi)};
        if (dR < dR_min) {
          w[i] = 0.0;
          return;
        }
      }
    }

    // electroweak gauge boson resonance: invariant mass and pT of the
    // (lepton, lepton) system (first two leptons, as in the Kokkos original)
    int p1 {-1};
    int p2 {-1};
    for (int p {2}; p < n_ptcl; ++p) {
      if (!detail_cuts::is_lepton_dev(ptcl[p]))
        continue;
      if (p1 == -1)
        p1 = p;
      else
        p2 = p;
    }
    if (p1 != -1 && p2 != -1) {
      const std::size_t o1 {i * e_s0 + static_cast<std::size_t>(p1) * e_s1};
      const std::size_t o2 {i * e_s0 + static_cast<std::size_t>(p2) * e_s1};
      const double E {e[o1] + e[o2]};
      const double PX {px[o1] + px[o2]};
      const double PY {py[o1] + py[o2]};
      const double PZ {pz[o1] + pz[o2]};
      // Vec4::abs2(): e*e - px*px - py*py - pz*pz
      const double ll_m2 {E * E - PX * PX - PY * PY - PZ * PZ};
      if (ll_m2 < ll_m2_min || ll_m2_max < ll_m2) {
        w[i] = 0.0;
        return;
      }
      const double pT {sycl::sqrt(PX * PX + PY * PY)};
      if (pT < ll_pT_min) {
        w[i] = 0.0;
        return;
      }
    }
  });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
