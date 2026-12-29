#pragma once

// Native SYCL replacements for the phase-space biasing kernels:
// vpt_phase_space_bias, max_htp_vpt_phase_space_bias and
// max_htp_ttpt_phase_space_bias. The arithmetic follows the Kokkos originals
// in phase_space_manipulator_kernel.h operation-for-operation so results are
// bitwise-identical.

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>
#include <cstdint>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

namespace detail_phase_space_bias {

constexpr int ELECTRON_DEV {11};
constexpr int TAU_NEUTRINO_DEV {16};
constexpr int TOP_QUARK_DEV {6};

inline bool is_lepton_dev(int p)
{
  const int a = p < 0 ? -p : p;
  return a >= ELECTRON_DEV && a <= TAU_NEUTRINO_DEV;
}

} // namespace detail_phase_space_bias

// vpt_phase_space_bias: ps_bias = v_mom.m_perp2() / 400, where v_mom is the
// summed 4-momentum of the final-state leptons. 0 if w == 0.
inline void vpt_phase_space_bias(const double* e, std::size_t e0, std::size_t e1,
                                 const double* px, std::size_t x0, std::size_t x1,
                                 const double* py, std::size_t y0, std::size_t y1,
                                 const double* pz, std::size_t z0, std::size_t z1,
                                 const int* ptcl,
                                 const double* w,
                                 double* ps_bias,
                                 int n_ptcl,
                                 std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0) {
      ps_bias[i] = 0.0;
      return;
    }
    double vE {0.0}, vpx {0.0}, vpy {0.0}, vpz {0.0};
    for (int p {2}; p < n_ptcl; ++p) {
      if (!detail_phase_space_bias::is_lepton_dev(ptcl[p]))
        continue;
      vE += e[i * e0 + static_cast<std::size_t>(p) * e1];
      vpx += px[i * x0 + static_cast<std::size_t>(p) * x1];
      vpy += py[i * y0 + static_cast<std::size_t>(p) * y1];
      vpz += pz[i * z0 + static_cast<std::size_t>(p) * z1];
    }
    // Vec4::m_perp2() == p_plus * p_minus == (E + pz) * (E - pz)
    ps_bias[i] = (vE + vpz) * (vE - vpz) / 400.0;
  });
  fence();
}

// max_htp_vpt_phase_space_bias: ps_bias = max(h_tp^2, v_mom.m_perp2()) / 400,
// where h_tp sums p_perp of non-lepton final-state particles and v_mom is the
// summed 4-momentum of the leptons. 0 if w == 0.
inline void max_htp_vpt_phase_space_bias(const double* e, std::size_t e0, std::size_t e1,
                                         const double* px, std::size_t x0, std::size_t x1,
                                         const double* py, std::size_t y0, std::size_t y1,
                                         const double* pz, std::size_t z0, std::size_t z1,
                                         const int* ptcl,
                                         const double* w,
                                         double* ps_bias,
                                         int n_ptcl,
                                         std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0) {
      ps_bias[i] = 0.0;
      return;
    }
    double h_tp {0.0};
    double vE {0.0}, vpx {0.0}, vpy {0.0}, vpz {0.0};
    for (int p {2}; p < n_ptcl; ++p) {
      const double ppx {px[i * x0 + static_cast<std::size_t>(p) * x1]};
      const double ppy {py[i * y0 + static_cast<std::size_t>(p) * y1]};
      if (detail_phase_space_bias::is_lepton_dev(ptcl[p])) {
        vE += e[i * e0 + static_cast<std::size_t>(p) * e1];
        vpx += ppx;
        vpy += ppy;
        vpz += pz[i * z0 + static_cast<std::size_t>(p) * z1];
      }
      else {
        h_tp += sycl::sqrt(ppx * ppx + ppy * ppy);
      }
    }
    const double htp2 {h_tp * h_tp};
    const double vpt2 {(vE + vpz) * (vE - vpz)};
    const double bias {htp2 > vpt2 ? htp2 : vpt2};
    ps_bias[i] = bias / 400.0;
  });
  fence();
}

// max_htp_ttpt_phase_space_bias: ps_bias = max(h_tp^2, tt_pt^2 / 4)^2 / 900,
// where h_tp sums p_perp of all non-top final-state particles and tt_pt sums
// p_perp of the top/anti-top quarks (|ptcl| == 6). 0 if w == 0.
inline void max_htp_ttpt_phase_space_bias(const double* e, std::size_t e0, std::size_t e1,
                                          const double* px, std::size_t x0, std::size_t x1,
                                          const double* py, std::size_t y0, std::size_t y1,
                                          const double* pz, std::size_t z0, std::size_t z1,
                                          const int* ptcl,
                                          const double* w,
                                          double* ps_bias,
                                          int n_ptcl,
                                          std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  (void)e; (void)e0; (void)e1; (void)pz; (void)z0; (void)z1;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(batch_size), [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= batch_size)
      return;
    if (w[i] == 0.0) {
      ps_bias[i] = 0.0;
      return;
    }
    double h_tp {0.0};
    double tt_pt {0.0};
    for (int p {2}; p < n_ptcl; ++p) {
      const int pt {ptcl[p]};
      const double ppx {px[i * x0 + static_cast<std::size_t>(p) * x1]};
      const double ppy {py[i * y0 + static_cast<std::size_t>(p) * y1]};
      const double pperp {sycl::sqrt(ppx * ppx + ppy * ppy)};
      if ((pt < 0 ? -pt : pt) == detail_phase_space_bias::TOP_QUARK_DEV)
        tt_pt += pperp;
      else
        h_tp += pperp;
    }
    const double htp2 {h_tp * h_tp};
    const double tt_mean_pt2 {tt_pt * tt_pt / 4.0};
    const double bias {htp2 > tt_mean_pt2 ? htp2 : tt_mean_pt2};
    ps_bias[i] = bias * bias / 900.0;
  });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
