// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Independent soft-gluon finite-limit audit for e+e- -> q qbar g V+I.
//
// The Tier-3 pole and beta0 scale checks are necessary but do not determine
// the finite hard remainder.  This host-only diagnostic evaluates the
// qcdloop-kokkos scalar-integral combination used by the current vi-ee3j
// fallback (Fq, G and the symmetric pole-free massless-box average) in the
// soft-gluon limit y13=y23=eps, y12=1-2eps at mu_R^2=s, and compares
//
//   (V_fin+I_fin)/Born -> (alpha_s/2pi) * 2 C_F,
//
// the exact 2-parton soft-factorization limit.  All logarithms below are
// real parts of qcdloop's L=ln(mu_R^2/(-s-i0)); the pi^2 terms in Re(L^2)
// are essential for a faithful finite-part audit.  The default prints the
// audit and exits successfully; --check-soft returns nonzero if the
// requested tolerance is missed, so it can gate future ERT kernels.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double c_f = 4.0 / 3.0;
constexpr double c_a = 3.0;
constexpr double t_r = 0.5;
constexpr int n_f = 5;
constexpr double beta0 = (11.0 * c_a - 4.0 * t_r * n_f) / 3.0;
constexpr double g0 =
    c_a * (67.0 / 18.0 - 0.5 * pi * pi) - (10.0 / 9.0) * t_r * n_f;
constexpr double t_qq = 0.5 * c_a - c_f;
constexpr double t_qg = -0.5 * c_a;

struct Audit_point {
  double eps;
  double pole2;
  double pole1;
  double vi_over_born;
  double born;
};

Audit_point audit(double eps, double alpha_s)
{
  const double y12 = 1.0 - 2.0 * eps;
  const double y13 = eps;
  const double y23 = eps;
  const double l12 = -std::log(y12);
  const double l13 = -std::log(y13);
  const double l23 = -std::log(y23);
  const double l[3] = {l12, l13, l23};

  // qcdloop: s*TR = 1/eps^2 + L/eps + L^2/2, BB = 1/eps + 2 + L.
  double fq2[3] = {-2.0, -2.0, -2.0};
  double fq1[3], fq0[3], g2[3], g1[3], g0v[3];
  for (int j = 0; j < 3; ++j) {
    fq1[j] = -2.0 * l[j] - 3.0;
    fq0[j] = -l[j] * l[j] + pi * pi - 3.0 * l[j] - 8.0;
    g2[j] = c_a;
    g1[j] = c_a * l[j] + 0.5 * beta0;
    g0v[j] = 0.5 * c_a * (l[j] * l[j] - pi * pi) + beta0
             + 0.5 * beta0 * l[j];
  }
  const double bs2 = 0.0, bs1 = 1.0, bs0 = 2.0; // BB(s), L_s=0

  const double v2 =
      -t_qq * fq2[0] - 0.5 * t_qg * fq2[1] - 0.5 * t_qg * fq2[2]
      + (t_qg / c_a) * g2[1] + (t_qg / c_a) * g2[2]
      + 0.5 * beta0 * bs2;
  const double v1 =
      -t_qq * fq1[0] - 0.5 * t_qg * fq1[1] - 0.5 * t_qg * fq1[2]
      + (t_qg / c_a) * g1[1] + (t_qg / c_a) * g1[2]
      + 0.5 * beta0 * bs1 - 0.5 * beta0;
  double v0 =
      -t_qq * fq0[0] - 0.5 * t_qg * fq0[1] - 0.5 * t_qg * fq0[2]
      + (t_qg / c_a) * g0v[1] + (t_qg / c_a) * g0v[2]
      + 0.5 * beta0 * bs0;

  // Pole-free massless-box average: -ln^2(s_ac/s_ab)-pi^2 per pairing.
  const double f0 = -std::pow(std::log(y23 / y12), 2) - pi * pi;
  const double f1 = -std::pow(std::log(y23 / y13), 2) - pi * pi;
  const double f2 = -std::pow(std::log(y13 / y12), 2) - pi * pi;
  v0 += (f0 + f1 + f2) / 3.0;

  auto add_i = [](double w, double a, double b, double c, double l,
                  double& i2, double& i1, double& i0) {
    i2 += w * a;
    i1 += w * (b + a * l);
    i0 += w * (c + b * l + 0.5 * a * l * l);
  };
  double i2 = 0.0, i1 = 0.0, i0 = 0.0;
  add_i(-2.0 * t_qq / c_f, c_f, 1.5 * c_f,
        c_f * (5.0 - 0.5 * pi * pi), l12, i2, i1, i0);
  add_i(-t_qg / c_f, c_f, 1.5 * c_f, c_f * (5.0 - 0.5 * pi * pi),
        l13, i2, i1, i0);
  add_i(-t_qg / c_f, c_f, 1.5 * c_f, c_f * (5.0 - 0.5 * pi * pi),
        l23, i2, i1, i0);
  add_i(-t_qg / c_a, c_a, 0.5 * beta0, g0, l13, i2, i1, i0);
  add_i(-t_qg / c_a, c_a, 0.5 * beta0, g0, l23, i2, i1, i0);

  const double born =
      ((1.0 - y23) * (1.0 - y23) + (1.0 - y13) * (1.0 - y13))
      / (y13 * y23);
  const double pref = alpha_s / (2.0 * pi);
  return {eps, v2 + i2, v1 + i1, pref * (v0 + i0), born};
}

} // namespace

int main(int argc, char** argv)
{
  bool check_soft = false;
  double alpha_s = 0.118;
  double tol = 1e-3;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--check-soft")
      check_soft = true;
    else if (arg == "--alpha-s" && i + 1 < argc)
      alpha_s = std::atof(argv[++i]);
    else if (arg == "--tol" && i + 1 < argc)
      tol = std::atof(argv[++i]);
  }

  const double expected = alpha_s / (2.0 * pi) * 2.0 * c_f;
  bool ok = true;
  std::cout << std::setprecision(17);
  std::cout << "expected_vi_over_born " << expected << '\n';
  for (const double eps : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}) {
    const Audit_point p = audit(eps, alpha_s);
    const double err = std::abs(p.vi_over_born - expected);
    const bool point_ok = err <= tol * std::max(1.0, std::abs(expected));
    ok = ok && point_ok;
    std::cout << "eps=" << p.eps << " pole2=" << p.pole2
              << " pole1=" << p.pole1 << " vi_over_born=" << p.vi_over_born
              << " born=" << p.born << " soft_ok=" << point_ok << '\n';
  }
  std::cout << "soft_limit_ok " << ok << '\n';
  return check_soft && !ok ? 1 : 0;
}
