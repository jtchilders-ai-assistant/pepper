/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SYCL_PDF_GRID_H
#define PEPPER_SYCL_PDF_GRID_H

// Native SYCL replacement for the Kokkos-LHAPDF KKPDF/KKInterpolator pair.
//
// The LHAPDF "logcubic" interpolator used by KKPDF is a tensor-product cubic
// spline on a (log x, log Q^2) knot grid.  KKPDF precomputes the four x-cubic
// coefficients per (ix, iq2, flavour) cell; the Q^2 direction is a cubic
// Hermite interpolation whose slopes are finite differences of the two
// neighbouring x-cubic values.  This header reproduces that arithmetic
// verbatim (same operation order) in native SYCL, so results are bitwise
// identical to KKInterpolator::_xfxQ2 for the same grid data.
//
// The fused xfxQ2 entry point evaluates a set of flavours for BOTH incoming
// hadrons in a single launch: the Q^2 binary search, the Q^2 cell weights and
// the Hermite basis are shared by all flavours and by x1/x2, and each flavour
// only pays its own x binary search and two x-cubic evaluations.

#include "sycl_context.h"

#include "pepper/config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if PEPPER_HAS_NATIVE_SYCL && LHAPDF_FOUND

#include "LHAPDF/AlphaS.h"
#include "LHAPDF/GridPDF.h"

namespace pepper::sycl_engine {
namespace pdf_grid_detail {

struct Device_grid {
  const double* xknots;
  const double* q2knots;
  const double* coeffs;
  const int* lookup;
  std::size_t nx;
  std::size_t nq;
  std::size_t np;
};

struct Device_alphas {
  const double* q2knots;
  const double* values;
  std::size_t n;
};

struct Flavour_outputs {
  int n;
  int pid[13];
  double* out1[13];
  double* out2[13];
};

// Verbatim transcription of GPUInterpolator::_binarySearch (KKInterpolator.h).
// `r` is the last valid cell index (number of knots minus 2), which keeps the
// m+1 probe in range even when x equals the final knot.
inline std::size_t binary_search(double x, const double* knots, std::size_t r)
{
  int l = 0;
  int rr = static_cast<int>(r);
  while (l <= rr) {
    std::size_t m = static_cast<std::size_t>(l + (rr - l) / 2);
    if (knots[m] <= x && x <= knots[m + 1])
      return m;
    if (knots[m] < x)
      l = static_cast<int>(m) + 1;
    else
      rr = static_cast<int>(m) - 1;
  }
  return 0;
}

// Verbatim transcription of GPUInterpolator::_interpolateCubic (4 coeffs).
inline double interpolate_cubic(double x, const double* coeffs, std::size_t index)
{
  const double x2 = x * x;
  const double x3 = x2 * x;
  return coeffs[index + 0] * x3 + coeffs[index + 1] * x2 +
         coeffs[index + 2] * x + coeffs[index + 3];
}

// Verbatim transcription of GPUInterpolator::_interpolateCubic (Hermite form).
inline double interpolate_cubic(double T, double VL, double VDL, double VH,
                                double VDH)
{
  const double t2 = T * T;
  const double t3 = t2 * T;
  const double p0 = (2 * t3 - 3 * t2 + 1) * VL;
  const double m0 = (t3 - 2 * t2 + T) * VDL;
  const double p1 = (-2 * t3 + 3 * t2) * VH;
  const double m1 = (t3 - t2) * VDH;
  return p0 + m0 + p1 + m1;
}

// Flavour-independent coordinate powers and Hermite basis, hoisted out of the
// all-flavour loop.  The expressions are intentionally the same as in
// interpolate_cubic(), so the result is bitwise identical.
inline std::size_t coeff_index(std::size_t ix, std::size_t iq2, std::size_t id,
                               const Device_grid& g);

inline double x_cubic_with_powers(const Device_grid& g, double x, double x2,
                                  double x3, std::size_t ix, std::size_t iq2,
                                  std::size_t id)
{
  const double* c = g.coeffs + coeff_index(ix, iq2, id, g);
  return c[0] * x3 + c[1] * x2 + c[2] * x + c[3];
}

inline void hermite_weights(double T, double& w0, double& w1, double& w2,
                            double& w3)
{
  const double t2 = T * T;
  const double t3 = t2 * T;
  w0 = 2 * t3 - 3 * t2 + 1;
  w1 = t3 - 2 * t2 + T;
  w2 = -2 * t3 + 3 * t2;
  w3 = t3 - t2;
}

// Q^2 Hermite interpolation with the basis weights precomputed once per event.
inline double q2_interpolate_with_weights(
    const Device_grid& g, double dlogq_0, double dlogq_1, double dlogq_2,
    std::size_t iq2, bool lower, bool upper, double vl, double vh,
    double w0, double w1, double w2, double w3, double tlogx, double x2,
    double x3, std::size_t ix, std::size_t id)
{
  double vdl;
  double vdh;
  if (lower) {
    vdl = (vh - vl);
    const double vhh =
        x_cubic_with_powers(g, tlogx, x2, x3, ix, iq2 + 2, id);
    vdh = (vdl + (vhh - vh) * dlogq_1 * dlogq_2) * 0.5;
  } else if (upper) {
    vdh = (vh - vl);
    const double vll =
        x_cubic_with_powers(g, tlogx, x2, x3, ix, iq2 - 1, id);
    vdl = (vdh + (vl - vll) * dlogq_1 * dlogq_0) * 0.5;
  } else {
    const double vll =
        x_cubic_with_powers(g, tlogx, x2, x3, ix, iq2 - 1, id);
    vdl = ((vh - vl) + (vl - vll) * dlogq_1 * dlogq_0) * 0.5;
    const double vhh =
        x_cubic_with_powers(g, tlogx, x2, x3, ix, iq2 + 2, id);
    vdh = ((vh - vl) + (vhh - vh) * dlogq_1 * dlogq_2) * 0.5;
  }
  return w0 * vl + w1 * vdl + w2 * vh + w3 * vdh;
}

inline std::size_t coeff_index(std::size_t ix, std::size_t iq2, std::size_t id,
                               const Device_grid& g)
{
  return ix * g.nq * g.np * 4 + iq2 * g.np * 4 + id * 4;
}

// One x-cubic evaluation at fixed (ix, iq2, id).
inline double x_cubic(const Device_grid& g, double tlogx, std::size_t ix,
                      std::size_t iq2, std::size_t id)
{
  return interpolate_cubic(tlogx, g.coeffs, coeff_index(ix, iq2, id, g));
}

// Q^2 Hermite interpolation between iq2 and iq2+1, with the same one-sided
// slope stencils as KKInterpolator::_interpolate.
inline double q2_interpolate(const Device_grid& g, double tlogq, double dlogq_0,
                             double dlogq_1, double dlogq_2, std::size_t iq2,
                             bool lower, bool upper, double vl, double vh,
                             double tlogx, std::size_t ix, std::size_t id)
{
  double vdl;
  double vdh;
  if (lower) {
    vdl = (vh - vl);
    const double vhh = x_cubic(g, tlogx, ix, iq2 + 2, id);
    vdh = (vdl + (vhh - vh) * dlogq_1 * dlogq_2) * 0.5;
  } else if (upper) {
    vdh = (vh - vl);
    const double vll = x_cubic(g, tlogx, ix, iq2 - 1, id);
    vdl = (vdh + (vl - vll) * dlogq_1 * dlogq_0) * 0.5;
  } else {
    const double vll = x_cubic(g, tlogx, ix, iq2 - 1, id);
    vdl = ((vh - vl) + (vl - vll) * dlogq_1 * dlogq_0) * 0.5;
    const double vhh = x_cubic(g, tlogx, ix, iq2 + 2, id);
    vdh = ((vh - vl) + (vhh - vh) * dlogq_1 * dlogq_2) * 0.5;
  }
  return interpolate_cubic(tlogq, vl, vdl, vh, vdh);
}

inline double ddlogq_forward(std::size_t i, const double* alphas,
                             const double* logq2s)
{
  return (alphas[i + 1] - alphas[i]) / (logq2s[i + 1] - logq2s[i]);
}

inline double ddlogq_backward(std::size_t i, const double* alphas,
                              const double* logq2s)
{
  return (alphas[i] - alphas[i - 1]) / (logq2s[i] - logq2s[i - 1]);
}

inline double ddlogq_central(std::size_t i, const double* alphas,
                             const double* logq2s)
{
  return 0.5 * (ddlogq_forward(i, alphas, logq2s) +
                ddlogq_backward(i, alphas, logq2s));
}

} // namespace pdf_grid_detail

class Pdf_grid {
public:
  Pdf_grid(const std::string& setname, int member)
  {
    using namespace pdf_grid_detail;
    LHAPDF::GridPDF gridpdf(setname, member);
    gridpdf.setInterpolator(std::string("logcubic"));

    const std::vector<std::size_t>& shape = gridpdf.Data().setShape();
    nx_ = shape[0];
    nq_ = shape[1];
    np_ = shape[2];
    const std::vector<double>& xknots = gridpdf.Data().logxs();
    const std::vector<double>& q2knots = gridpdf.Data().logq2s();
    const std::vector<double>& coeffs = gridpdf.Data().setCoeffs();
    const std::vector<int>& lookup = gridpdf.Data().setLookup();

    d_xknots_ = alloc_and_copy(xknots);
    d_q2knots_ = alloc_and_copy(q2knots);
    d_coeffs_ = alloc_and_copy(coeffs);
    d_lookup_ = alloc_and_copy(lookup);

    const LHAPDF::AlphaS_Ipol& alpha_s =
        dynamic_cast<const LHAPDF::AlphaS_Ipol&>(gridpdf.alphaS());
    std::vector<double> as_q2 = alpha_s.getQ2Values();
    for (std::size_t i = 0; i < as_q2.size(); ++i)
      as_q2[i] = std::log(as_q2[i]);
    const std::vector<double>& as_values = alpha_s.getAlphaSValues();
    n_as_ = as_q2.size();
    d_as_q2knots_ = alloc_and_copy(as_q2);
    d_as_values_ = alloc_and_copy(as_values);

    queue().wait_and_throw();
  }

  ~Pdf_grid()
  {
    sycl::queue& q = queue();
    if (d_xknots_) sycl::free(d_xknots_, q);
    if (d_q2knots_) sycl::free(d_q2knots_, q);
    if (d_coeffs_) sycl::free(d_coeffs_, q);
    if (d_lookup_) sycl::free(d_lookup_, q);
    if (d_as_q2knots_) sycl::free(d_as_q2knots_, q);
    if (d_as_values_) sycl::free(d_as_values_, q);
  }

  Pdf_grid(const Pdf_grid&) = delete;
  Pdf_grid& operator=(const Pdf_grid&) = delete;

  // Evaluate one flavour for one x array (used by the generic fallback path).
  void xfxQ2(const double* x, const double* q2, double* out, int pid,
             int n) const
  {
    pdf_grid_detail::Flavour_outputs fo {};
    fo.n = 1;
    fo.pid[0] = pid;
    fo.out1[0] = out;
    fo.out2[0] = out;
    launch(x, x, q2, fo, n);
  }

  // Evaluate the selected Pepper cache slots for both hadrons in one launch.
  // `packed_slots` stores up to 13 four-bit (slot + 1) entries, terminated by
  // zero.  Slot s corresponds to cache plane s and LHAPDF id
  // (s == 6) ? 21 : s - 6, so neither pid nor output-pointer arrays need to be
  // passed into the device kernel.  Keeping the descriptor in scalar registers
  // avoids the private-array spills caused by dynamically indexed pointer
  // arrays in the original fused launcher.
  void xfxQ2_fused(const double* x1, const double* x2, const double* q2,
                   std::uint64_t packed_slots, double* out1, double* out2,
                   int n) const
  {
    launch_fused(x1, x2, q2, packed_slots, out1, out2, n);
  }

  // Native transcription of KKInterpolator::_alphas.
  void alphasQ2(const double* q2, double* out, int n) const
  {
    using namespace pdf_grid_detail;
    Device_alphas a {d_as_q2knots_, d_as_values_, n_as_};
    queue().parallel_for(sycl::range<1>(static_cast<std::size_t>(n)),
                         [=](sycl::id<1> idx) {
                           const int i = static_cast<int>(idx[0]);
                           const double logq2 = sycl::log(q2[i]);
                           if (logq2 < a.q2knots[0] ||
                               logq2 > a.q2knots[a.n - 1]) {
                             out[i] = 0;
                             return;
                           }
                           const std::size_t iq2 =
                                binary_search(logq2, a.q2knots, a.n - 2);
                           double didlogq2;
                           double di1dlogq2;
                           if (iq2 == 0 || a.q2knots[iq2] == a.q2knots[iq2 - 1]) {
                             didlogq2 = ddlogq_forward(iq2, a.values, a.q2knots);
                             di1dlogq2 =
                                 ddlogq_central(iq2 + 1, a.values, a.q2knots);
                           } else if (iq2 == a.n - 2 ||
                                      a.q2knots[iq2 + 1] == a.q2knots[iq2 + 2]) {
                             didlogq2 = ddlogq_central(iq2, a.values, a.q2knots);
                             di1dlogq2 =
                                 ddlogq_backward(iq2 + 1, a.values, a.q2knots);
                           } else {
                             didlogq2 = ddlogq_central(iq2, a.values, a.q2knots);
                             di1dlogq2 =
                                 ddlogq_central(iq2 + 1, a.values, a.q2knots);
                           }
                           const double dlogq2 = a.q2knots[iq2 + 1] - a.q2knots[iq2];
                           const double tlogq2 =
                               (logq2 - a.q2knots[iq2]) / dlogq2;
                           out[i] = interpolate_cubic(
                               tlogq2, a.values[iq2], didlogq2 * dlogq2,
                               a.values[iq2 + 1], di1dlogq2 * dlogq2);
                         });
  }

private:
  template <typename T>
  static T* alloc_and_copy(const std::vector<T>& host)
  {
    if (host.empty())
      return nullptr;
    sycl::queue& q = queue();
    T* dev = sycl::malloc_device<T>(host.size(), q);
    q.memcpy(dev, host.data(), host.size() * sizeof(T));
    return dev;
  }

  // Fused multi-slot launcher.  The flavour descriptor is a packed scalar and
  // cache output addresses are affine in the slot number, so the compiler can
  // keep the whole per-event state in registers.
  void launch_fused(const double* x1, const double* x2, const double* q2,
                    std::uint64_t packed_slots, double* out1, double* out2,
                    int n) const
  {
    using namespace pdf_grid_detail;
    Device_grid g {d_xknots_, d_q2knots_, d_coeffs_, d_lookup_, nx_, nq_, np_};
    const std::size_t stride = static_cast<std::size_t>(n);
    queue().parallel_for(
        sycl::range<1>(static_cast<std::size_t>(n)), [=](sycl::id<1> idx) {
          const int i = static_cast<int>(idx[0]);
          const double logq2 = sycl::log(q2[i]);
          const bool q2_ok = !(logq2 < g.q2knots[0] ||
                               logq2 > g.q2knots[g.nq - 1]);
          std::size_t iq2 = 0;
          double dlogq_0 = 0.0;
          double dlogq_1 = 0.0;
          double dlogq_2 = 0.0;
          double tlogq = 0.0;
          bool lower = false;
          bool upper = false;
          if (q2_ok) {
            iq2 = binary_search(logq2, g.q2knots, g.nq - 2);
            dlogq_1 = g.q2knots[iq2 + 1] - g.q2knots[iq2];
            tlogq = (logq2 - g.q2knots[iq2]) / dlogq_1;
            upper = ((iq2 + 1 == g.nq - 1) ||
                     (g.q2knots[iq2 + 1] == g.q2knots[iq2 + 2]));
            lower = ((iq2 == 0) || (g.q2knots[iq2] == g.q2knots[iq2 - 1]));
            if (!lower)
              dlogq_0 = 1.0 / (g.q2knots[iq2] - g.q2knots[iq2 - 1]);
            if (!upper)
              dlogq_2 = 1.0 / (g.q2knots[iq2 + 2] - g.q2knots[iq2 + 1]);
          }
          double qw0, qw1, qw2, qw3;
          hermite_weights(tlogq, qw0, qw1, qw2, qw3);

          const double logx1 = sycl::log(x1[i]);
          const bool x1_ok = !(logx1 < g.xknots[0] ||
                               logx1 > g.xknots[g.nx - 1]);
          std::size_t ix1 = 0;
          double tlogx1 = 0.0;
          if (x1_ok) {
            ix1 = binary_search(logx1, g.xknots, g.nx - 2);
            const double dlogx_1 = g.xknots[ix1 + 1] - g.xknots[ix1];
            tlogx1 = (logx1 - g.xknots[ix1]) / dlogx_1;
          }
          const double x1_2 = tlogx1 * tlogx1;
          const double x1_3 = x1_2 * tlogx1;

          const double logx2 = sycl::log(x2[i]);
          const bool x2_ok = !(logx2 < g.xknots[0] ||
                               logx2 > g.xknots[g.nx - 1]);
          std::size_t ix2 = 0;
          double tlogx2 = 0.0;
          if (x2_ok) {
            ix2 = binary_search(logx2, g.xknots, g.nx - 2);
            const double dlogx_1 = g.xknots[ix2 + 1] - g.xknots[ix2];
            tlogx2 = (logx2 - g.xknots[ix2]) / dlogx_1;
          }
          const double x2_2 = tlogx2 * tlogx2;
          const double x2_3 = x2_2 * tlogx2;

          std::uint64_t remaining = packed_slots;
          while (remaining != 0) {
            const int slot = static_cast<int>(remaining & 0xfu) - 1;
            remaining >>= 4;
            const int id = g.lookup[slot];
            double* const out1_slot = out1 + static_cast<std::size_t>(slot) * stride;
            double* const out2_slot = out2 + static_cast<std::size_t>(slot) * stride;
            if (id == -1 || !q2_ok) {
              out1_slot[i] = 0.0;
              out2_slot[i] = 0.0;
              continue;
            }
            const std::size_t uid = static_cast<std::size_t>(id);
            if (!x1_ok) {
              out1_slot[i] = 0.0;
            } else {
              const double vl =
                  x_cubic_with_powers(g, tlogx1, x1_2, x1_3, ix1, iq2, uid);
              const double vh = x_cubic_with_powers(g, tlogx1, x1_2, x1_3,
                                                    ix1, iq2 + 1, uid);
              out1_slot[i] = q2_interpolate_with_weights(
                  g, dlogq_0, dlogq_1, dlogq_2, iq2, lower, upper, vl, vh,
                  qw0, qw1, qw2, qw3, tlogx1, x1_2, x1_3, ix1, uid);
            }
            if (!x2_ok) {
              out2_slot[i] = 0.0;
            } else {
              const double vl =
                  x_cubic_with_powers(g, tlogx2, x2_2, x2_3, ix2, iq2, uid);
              const double vh = x_cubic_with_powers(g, tlogx2, x2_2, x2_3,
                                                    ix2, iq2 + 1, uid);
              out2_slot[i] = q2_interpolate_with_weights(
                  g, dlogq_0, dlogq_1, dlogq_2, iq2, lower, upper, vl, vh,
                  qw0, qw1, qw2, qw3, tlogx2, x2_2, x2_3, ix2, uid);
            }
          }
        });
  }

  void launch(const double* x1, const double* x2, const double* q2,
              const pdf_grid_detail::Flavour_outputs& fo, int n) const
  {
    using namespace pdf_grid_detail;
    Device_grid g {d_xknots_, d_q2knots_, d_coeffs_, d_lookup_, nx_, nq_, np_};
    queue().parallel_for(
        sycl::range<1>(static_cast<std::size_t>(n)), [=](sycl::id<1> idx) {
          const int i = static_cast<int>(idx[0]);
          const double logq2 = sycl::log(q2[i]);
          const bool q2_ok = !(logq2 < g.q2knots[0] ||
                               logq2 > g.q2knots[g.nq - 1]);
          std::size_t iq2 = 0;
          double dlogq_0 = 0.0;
          double dlogq_1 = 0.0;
          double dlogq_2 = 0.0;
          double tlogq = 0.0;
          bool lower = false;
          bool upper = false;
          if (q2_ok) {
            iq2 = binary_search(logq2, g.q2knots, g.nq - 2);
            dlogq_1 = g.q2knots[iq2 + 1] - g.q2knots[iq2];
            tlogq = (logq2 - g.q2knots[iq2]) / dlogq_1;
            upper = ((iq2 + 1 == g.nq - 1) ||
                     (g.q2knots[iq2 + 1] == g.q2knots[iq2 + 2]));
            lower = ((iq2 == 0) || (g.q2knots[iq2] == g.q2knots[iq2 - 1]));
            // Only form the one-sided differences actually used by the
            // selected Hermite stencil; avoids reading past the knot array.
            if (!lower)
              dlogq_0 = 1.0 / (g.q2knots[iq2] - g.q2knots[iq2 - 1]);
            if (!upper)
              dlogq_2 = 1.0 / (g.q2knots[iq2 + 2] - g.q2knots[iq2 + 1]);
          }

          const double logx1 = sycl::log(x1[i]);
          const bool x1_ok = !(logx1 < g.xknots[0] ||
                               logx1 > g.xknots[g.nx - 1]);
          std::size_t ix1 = 0;
          double tlogx1 = 0.0;
          if (x1_ok) {
            ix1 = binary_search(logx1, g.xknots, g.nx - 2);
            const double dlogx_1 = g.xknots[ix1 + 1] - g.xknots[ix1];
            tlogx1 = (logx1 - g.xknots[ix1]) / dlogx_1;
          }

          const double logx2 = sycl::log(x2[i]);
          const bool x2_ok = !(logx2 < g.xknots[0] ||
                               logx2 > g.xknots[g.nx - 1]);
          std::size_t ix2 = 0;
          double tlogx2 = 0.0;
          if (x2_ok) {
            ix2 = binary_search(logx2, g.xknots, g.nx - 2);
            const double dlogx_1 = g.xknots[ix2 + 1] - g.xknots[ix2];
            tlogx2 = (logx2 - g.xknots[ix2]) / dlogx_1;
          }

          for (int k = 0; k < fo.n; ++k) {
            int id = (fo.pid[k] == 21) ? 0 : fo.pid[k];
            id = g.lookup[id + 6];
            if (id == -1 || !q2_ok) {
              fo.out1[k][i] = 0.0;
              fo.out2[k][i] = 0.0;
              continue;
            }
            const std::size_t uid = static_cast<std::size_t>(id);
            if (!x1_ok) {
              fo.out1[k][i] = 0.0;
            } else {
              const double vl = x_cubic(g, tlogx1, ix1, iq2, uid);
              const double vh = x_cubic(g, tlogx1, ix1, iq2 + 1, uid);
              fo.out1[k][i] = q2_interpolate(
                  g, tlogq, dlogq_0, dlogq_1, dlogq_2, iq2, lower, upper,
                  vl, vh, tlogx1, ix1, uid);
            }
            if (!x2_ok) {
              fo.out2[k][i] = 0.0;
            } else {
              const double vl = x_cubic(g, tlogx2, ix2, iq2, uid);
              const double vh = x_cubic(g, tlogx2, ix2, iq2 + 1, uid);
              fo.out2[k][i] = q2_interpolate(
                  g, tlogq, dlogq_0, dlogq_1, dlogq_2, iq2, lower, upper,
                  vl, vh, tlogx2, ix2, uid);
            }
          }
        });
  }

  std::size_t nx_ {0};
  std::size_t nq_ {0};
  std::size_t np_ {0};
  std::size_t n_as_ {0};
  double* d_xknots_ {nullptr};
  double* d_q2knots_ {nullptr};
  double* d_coeffs_ {nullptr};
  int* d_lookup_ {nullptr};
  double* d_as_q2knots_ {nullptr};
  double* d_as_values_ {nullptr};
};

} // namespace pepper::sycl_engine

#endif // PEPPER_HAS_NATIVE_SYCL && LHAPDF_FOUND
#endif // PEPPER_SYCL_PDF_GRID_H