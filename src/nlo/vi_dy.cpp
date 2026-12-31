/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "vi_dy.h"

#include <Kokkos_Core.hpp>
#include "bubbleGPU.h"
#include "triangleGPU.h"

#include <cmath>
#include <cstdio>
#include <string>

namespace pepper::nlo {
namespace {

KOKKOS_INLINE_FUNCTION
double cs_initial_initial_i_eps2(double alpha_s) {
  constexpr double CF = 4.0 / 3.0;
  return alpha_s / (2.0 * M_PI) * CF * 2.0;
}

KOKKOS_INLINE_FUNCTION
double cs_initial_initial_i_eps1(double s, double mu_r, double alpha_s) {
  constexpr double CF = 4.0 / 3.0;
  const double ell = log(mu_r * mu_r / s);
  return alpha_s / (2.0 * M_PI) * CF * (3.0 + 2.0 * ell);
}

KOKKOS_INLINE_FUNCTION
double cs_initial_initial_i_fin(double s, double mu_r, double alpha_s) {
  constexpr double CF = 4.0 / 3.0;
  const double ell = log(mu_r * mu_r / s);
  return alpha_s / (2.0 * M_PI) * CF *
         (10.0 - M_PI * M_PI + 3.0 * ell + ell * ell);
}

KOKKOS_INLINE_FUNCTION
void vi_dy_kernel(const Kokkos::View<Kokkos::complex<double>*[3]>& res_bub,
                  const Kokkos::View<Kokkos::complex<double>*[3]>& res_tri,
                  const Kokkos::View<double*>& mu2,
                  const Kokkos::View<double*[2]>& bub_m,
                  const Kokkos::View<double*[1]>& bub_s,
                  const Kokkos::View<double*[3]>& tri_m,
                  const Kokkos::View<double*[3]>& tri_p,
                  double s, double mu_r, double alpha_s,
                  ViDyResult& out) {
  ql::BB<Kokkos::complex<double>, double, double>(
      res_bub, mu2, bub_m, bub_s, 0);
  ql::TR<Kokkos::complex<double>, double, double>(
      res_tri, mu2, tri_m, tri_p, 0);

  constexpr double CF = 4.0 / 3.0;
  const double pref = alpha_s / (2.0 * M_PI) * CF;

  // qcdloop output order: [eps^0, eps^-1, eps^-2]
  const auto b0 = res_bub(0, 0);
  const auto b1 = res_bub(0, 1);
  const auto b2 = res_bub(0, 2);
  const auto t0 = res_tri(0, 0);
  const auto t1 = res_tri(0, 1);
  const auto t2 = res_tri(0, 2);

  const double v2 = (-2.0 * s * t2 - 3.0 * b2).real();
  const double v1 = (-2.0 * s * t1 - 3.0 * b1).real();
  const double v0 = (-2.0 * s * t0 - 3.0 * b0).real() - 2.0;

  out.born = 1.0;
  out.v_eps2 = pref * v2;
  out.v_eps1 = pref * v1;
  out.v_fin = pref * v0;
  out.i_eps2 = cs_initial_initial_i_eps2(alpha_s);
  out.i_eps1 = cs_initial_initial_i_eps1(s, mu_r, alpha_s);
  out.i_fin = cs_initial_initial_i_fin(s, mu_r, alpha_s);
  out.vi_fin = out.v_fin + out.i_fin;
  const double d2 = out.v_eps2 + out.i_eps2;
  const double d1 = out.v_eps1 + out.i_eps1;
  out.rel_pole_err_eps2 =
      fabs(d2) / (fabs(out.v_eps2) > 1e-300 ? fabs(out.v_eps2) : 1.0);
  out.rel_pole_err_eps1 =
      fabs(d1) / (fabs(out.v_eps1) > 1e-300 ? fabs(out.v_eps1) : 1.0);
}

std::string fmt(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

} // namespace

ViDyResult evaluate_vi_dy(double s, double mu_r, double alpha_s) {
  Kokkos::View<Kokkos::complex<double>*[3]> res_bub("vi_dy_bub", 1);
  Kokkos::View<Kokkos::complex<double>*[3]> res_tri("vi_dy_tri", 1);
  Kokkos::View<double*> mu2("vi_dy_mu2", 1);
  Kokkos::View<double*[2]> bub_m("vi_dy_bub_m", 1);
  Kokkos::View<double*[1]> bub_s("vi_dy_bub_s", 1);
  Kokkos::View<double*[3]> tri_m("vi_dy_tri_m", 1);
  Kokkos::View<double*[3]> tri_p("vi_dy_tri_p", 1);
  Kokkos::View<ViDyResult> out("vi_dy_out", 1);

  auto h_mu2 = Kokkos::create_mirror_view(mu2);
  auto h_bub_m = Kokkos::create_mirror_view(bub_m);
  auto h_bub_s = Kokkos::create_mirror_view(bub_s);
  auto h_tri_m = Kokkos::create_mirror_view(tri_m);
  auto h_tri_p = Kokkos::create_mirror_view(tri_p);
  h_mu2(0) = mu_r * mu_r;
  h_bub_m(0, 0) = 0.0;
  h_bub_m(0, 1) = 0.0;
  h_bub_s(0, 0) = s;
  for (int k = 0; k < 3; ++k) {
    h_tri_m(0, k) = 0.0;
    h_tri_p(0, k) = 0.0;
  }
  h_tri_p(0, 2) = s;
  Kokkos::deep_copy(mu2, h_mu2);
  Kokkos::deep_copy(bub_m, h_bub_m);
  Kokkos::deep_copy(bub_s, h_bub_s);
  Kokkos::deep_copy(tri_m, h_tri_m);
  Kokkos::deep_copy(tri_p, h_tri_p);

  Kokkos::parallel_for(
      "pepper_vi_dy", 1, KOKKOS_LAMBDA(int) {
        vi_dy_kernel(res_bub, res_tri, mu2, bub_m, bub_s, tri_m, tri_p,
                     s, mu_r, alpha_s, out());
      });
  Kokkos::fence();

  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return h_out();
}

std::string vi_dy_json(const ViDyResult& r) {
  return "{\"born\": " + fmt(r.born) +
         ", \"v_eps2\": " + fmt(r.v_eps2) +
         ", \"v_eps1\": " + fmt(r.v_eps1) +
         ", \"v_fin\": " + fmt(r.v_fin) +
         ", \"i_eps2\": " + fmt(r.i_eps2) +
         ", \"i_eps1\": " + fmt(r.i_eps1) +
         ", \"i_fin\": " + fmt(r.i_fin) +
         ", \"vi_fin\": " + fmt(r.vi_fin) +
         ", \"rel_pole_err_eps2\": " + fmt(r.rel_pole_err_eps2) +
         ", \"rel_pole_err_eps1\": " + fmt(r.rel_pole_err_eps1) + "}";
}

} // namespace pepper::nlo
