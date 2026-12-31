// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nlo_engine.h"

#include <Kokkos_Core.hpp>
#include "bubbleGPU.h"
#include "triangleGPU.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace pepper::nlo {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double c_f = 4.0 / 3.0;

// n-point Gauss-Legendre rule on [0,1], computed at run time so that no
// quadrature table is hidden in the source.
void gauss_legendre_01(int n, std::vector<double>& x,
                       std::vector<double>& w)
{
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < n; ++i) {
    double z = std::cos(pi * (i + 0.75) / (n + 0.5));
    double dp = 0.0;
    for (int iter = 0; iter < 100; ++iter) {
      double p0 = 1.0;
      double p1 = z;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      dp = n * (z * p1 - p0) / (z * z - 1.0);
      const double dz = p1 / dp;
      z -= dz;
      if (std::abs(dz) < 1e-15)
        break;
    }
    // The rule above was computed on [-1,1]; map it to [0,1].
    x[i] = 0.5 * (z + 1.0);
    w[i] = 1.0 / ((1.0 - z * z) * dp * dp);
  }
}

} // namespace

Ee2jViResult evaluate_ee2j_vi(double s, double mu_r, double alpha_s)
{
  Ee2jViResult out;
  out.born = 1.0;

  const double mu2 = mu_r * mu_r;
  Kokkos::View<ql::complex*[3]> bub("nlo_bub", 1);
  Kokkos::View<ql::complex*[3]> tri("nlo_tri", 1);
  Kokkos::View<double*> mu2_v("nlo_mu2", 1);
  Kokkos::View<double*[2]> mb_v("nlo_mb", 1);
  Kokkos::View<double*[1]> pb_v("nlo_pb", 1);
  Kokkos::View<double*[3]> mt_v("nlo_mt", 1);
  Kokkos::View<double*[3]> pt_v("nlo_pt", 1);

  auto h_mu2 = Kokkos::create_mirror_view(mu2_v);
  auto h_mb = Kokkos::create_mirror_view(mb_v);
  auto h_pb = Kokkos::create_mirror_view(pb_v);
  auto h_mt = Kokkos::create_mirror_view(mt_v);
  auto h_pt = Kokkos::create_mirror_view(pt_v);
  h_mu2(0) = mu2;
  h_mb(0, 0) = 0.0;
  h_mb(0, 1) = 0.0;
  h_pb(0, 0) = s;
  for (int k = 0; k < 3; ++k) {
    h_mt(0, k) = 0.0;
    h_pt(0, k) = (k == 2) ? s : 0.0;
  }
  Kokkos::deep_copy(mu2_v, h_mu2);
  Kokkos::deep_copy(mb_v, h_mb);
  Kokkos::deep_copy(pb_v, h_pb);
  Kokkos::deep_copy(mt_v, h_mt);
  Kokkos::deep_copy(pt_v, h_pt);

  Kokkos::parallel_for(
      "pepper_nlo_ee2j_form_factor", Kokkos::RangePolicy<>(0, 1),
      KOKKOS_LAMBDA(const int i) {
        ql::BB(bub, mu2_v, mb_v, pb_v, i);
        ql::TR(tri, mu2_v, mt_v, pt_v, i);
      });
  Kokkos::fence();

  auto h_bub = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bub);
  auto h_tri = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tri);

  // qcdloop: I2 = 1/eps + 2 + L, I3 = (1/s)(1/eps^2 + L/eps + L^2/2)
  // with L = ln(mu2/(-s-i0)).  The qcdloop and CS prefactors agree through
  // O(eps^2), so no additional conversion of the finite part is needed.
  const ql::complex v2 = -2.0 * s * h_tri(0, 2) - 3.0 * h_bub(0, 2);
  const ql::complex v1 = -2.0 * s * h_tri(0, 1) - 3.0 * h_bub(0, 1);
  const ql::complex v0 =
      -2.0 * s * h_tri(0, 0) - 3.0 * h_bub(0, 0) - ql::complex(2.0, 0.0);

  const double ell = std::log(mu2 / s);
  const double pref = alpha_s / (2.0 * pi) * c_f;
  out.v_eps2 = pref * v2.real();
  out.v_eps1 = pref * v1.real();
  out.v_fin = pref * v0.real();
  out.i_eps2 = pref * 2.0;
  out.i_eps1 = pref * (2.0 * ell + 3.0);
  out.i_fin = pref * (ell * ell + 3.0 * ell + 10.0 - pi * pi);
  out.vi_fin = out.v_fin + out.i_fin;
  out.rel_pole_err_eps2 = std::abs(out.v_eps2 + out.i_eps2) /
                          std::max({std::abs(out.v_eps2), std::abs(out.i_eps2),
                                    1e-30});
  out.rel_pole_err_eps1 = std::abs(out.v_eps1 + out.i_eps1) /
                          std::max({std::abs(out.v_eps1), std::abs(out.i_eps1),
                                    1e-30});
  return out;
}

double ee2j_real_correction(double alpha_s)
{
  // In the (y,y') triangle y=s_qg/s, y'=s_qbar g/s, y+y'<=1,
  // x_q=1-y', x_qbar=1-y, x_g=y+y'.  With the two standard final-final
  // dipoles (i=q/qbar, j=g, k=qbar/q),
  //
  //   D_i = C_F/(1-x_k) [2/x_g - 1 - z_i],
  //   z_q = (1-x_g)/x_qbar, z_qbar = (1-x_g)/x_q,
  //
  // the exact real matrix element R = C_F (x_q^2+x_qbar^2)/((1-x_q)(1-x_qbar))
  // and R-D can be simplified analytically to
  //
  //   R-D = -C_F [ y/(1-y') + y'/(1-y) ].
  //
  // The remaining integral is finite.  We integrate it (including the
  // Jacobian y'=(1-y)v) with a tensor Gauss-Legendre rule on the GPU.
  constexpr int n = 24;
  std::vector<double> gx, gw;
  gauss_legendre_01(n, gx, gw);
  Kokkos::View<double*> x_v("nlo_gl_x", n);
  Kokkos::View<double*> w_v("nlo_gl_w", n);
  auto h_x = Kokkos::create_mirror_view(x_v);
  auto h_w = Kokkos::create_mirror_view(w_v);
  for (int i = 0; i < n; ++i) {
    h_x(i) = gx[i];
    h_w(i) = gw[i];
  }
  Kokkos::deep_copy(x_v, h_x);
  Kokkos::deep_copy(w_v, h_w);

  double integral = 0.0;
  Kokkos::parallel_reduce(
      "pepper_nlo_ee2j_real_dipole_integral", n * n,
      KOKKOS_LAMBDA(const int idx, double& sum) {
        const int iu = idx / n;
        const int iv = idx % n;
        const double y = x_v(iu);
        const double v = x_v(iv);
        const double yp = (1.0 - y) * v;
        const double jac = 1.0 - y;
        const double r_minus_d = -(y / (1.0 - yp) + yp / (1.0 - y));
        sum += w_v(iu) * w_v(iv) * jac * r_minus_d;
      },
      integral);
  Kokkos::fence();

  return alpha_s / (2.0 * pi) * c_f * integral;
}

double ee2j_weight_factor(double s, double mu_r, double alpha_s,
                          const std::string& mode)
{
  if (mode == "born")
    return 1.0;
  const auto vi = evaluate_ee2j_vi(s, mu_r, alpha_s);
  const double real = ee2j_real_correction(alpha_s);
  if (mode == "vi")
    return 1.0 + vi.vi_fin;
  if (mode == "real")
    return 1.0 + real;
  return 1.0 + vi.vi_fin + real;
}

} // namespace pepper::nlo