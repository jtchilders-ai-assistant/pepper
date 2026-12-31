// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Colour-correlated Catani-Seymour I(epsilon) insertion for the massless
// final-state processes e+e- -> q qbar and e+e- -> q qbar g.
//
// The returned coefficients multiply B * alpha_s/(2*pi), where B is the
// corresponding Born interference.  They are in the qcdloop-kokkos
// c_Gamma convention; c_Gamma and (4*pi)^eps/Gamma(1-eps) agree through
// O(eps^2), which is all that is needed for the pole/finite decomposition.
//
// For each ordered pair (i,j), i != j, the insertion is
//
//   -T_i.T_j/T_i^2 * V_i(eps) * exp(eps*L_ij),  L_ij=ln(mu_r^2/s_ij),
//
// with
//
//   V_q = C_F [1/eps^2 + 3/(2 eps) + 5 - pi^2/2],
//   V_g = C_A/eps^2 + beta_0/(2 eps)
//         + C_A (67/18 - pi^2/2) - (10/9) T_R n_f.
//
// For q qbar g the colour correlations are
//
//   T_q.T_qbar = C_A/2-C_F,  T_q.T_g = T_qbar.T_g = -C_A/2.
//
// Summing ordered pairs gives the double-pole coefficient 2*C_F+C_A and,
// at a common logarithm, the single-pole coefficient 3*C_F+beta_0/2.

#ifndef PEPPER_NLO_EE3J_INSERTION_H
#define PEPPER_NLO_EE3J_INSERTION_H

#include <Kokkos_Core.hpp>

namespace pepper::nlo {

struct Insertion_laurent {
  // Coefficients of eps^0, eps^-1 and eps^-2, in qcdloop output order.
  double c0 {0.0};
  double c1 {0.0};
  double c2 {0.0};
};

namespace detail {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double c_f = 4.0 / 3.0;
constexpr double c_a = 3.0;
constexpr double t_r = 0.5;

KOKKOS_INLINE_FUNCTION
Insertion_laurent add_vi_term(Insertion_laurent out, double weight,
                              double a, double b, double c, double log_mu2_sij)
{
  out.c2 += weight * a;
  out.c1 += weight * (b + a * log_mu2_sij);
  out.c0 += weight
            * (c + b * log_mu2_sij
               + 0.5 * a * log_mu2_sij * log_mu2_sij);
  return out;
}

} // namespace detail

// I(epsilon) for e+e- -> q qbar, with s_qq = s.  The overall factor
// (mu_r^2/s)^epsilon is kept explicit, matching CS Eq. (6.66).
KOKKOS_INLINE_FUNCTION
Insertion_laurent cs_i_qqbar(double s, double mu_r)
{
  const double log_mu2_s = Kokkos::log(mu_r * mu_r / s);
  return detail::add_vi_term({}, 2.0, detail::c_f, 1.5 * detail::c_f,
                             detail::c_f * (5.0 - 0.5 * detail::pi * detail::pi),
                             log_mu2_s);
}

// Raw I(epsilon) coefficients for e+e- -> q(p3) qbar(p4) g(p5), with
// y12=s_qqbar/s, y13=s_qg/s, y23=s_qbarg/s.  These are the coefficients
// after expanding every (mu_r^2/s_ij)^epsilon; they can be added directly
// to the Laurent coefficients returned by qcdloop-kokkos at scale mu_r.
KOKKOS_INLINE_FUNCTION
Insertion_laurent cs_i_ee3j_raw(double y12, double y13, double y23,
                                double s, double mu_r, int nf)
{
  const double l12 = Kokkos::log(mu_r * mu_r / (s * y12));
  const double l13 = Kokkos::log(mu_r * mu_r / (s * y13));
  const double l23 = Kokkos::log(mu_r * mu_r / (s * y23));

  const double t_qq = 0.5 * detail::c_a - detail::c_f;
  const double t_qg = -0.5 * detail::c_a;

  Insertion_laurent out;
  // q qbar and qbar q (ordered), both with L_12.
  out = detail::add_vi_term(out, -2.0 * t_qq / detail::c_f, detail::c_f,
                            1.5 * detail::c_f,
                            detail::c_f * (5.0 - 0.5 * detail::pi * detail::pi),
                            l12);
  // q g and qbar g: quark leg first.
  out = detail::add_vi_term(out, -t_qg / detail::c_f, detail::c_f,
                            1.5 * detail::c_f,
                            detail::c_f * (5.0 - 0.5 * detail::pi * detail::pi),
                            l13);
  out = detail::add_vi_term(out, -t_qg / detail::c_f, detail::c_f,
                            1.5 * detail::c_f,
                            detail::c_f * (5.0 - 0.5 * detail::pi * detail::pi),
                            l23);
  // g q and g qbar: gluon leg first.
  const double beta0 = (11.0 * detail::c_a - 4.0 * detail::t_r * nf) / 3.0;
  const double g0 =
      detail::c_a * (67.0 / 18.0 - 0.5 * detail::pi * detail::pi)
      - (10.0 / 9.0) * detail::t_r * nf;
  out = detail::add_vi_term(out, -t_qg / detail::c_a, detail::c_a,
                            0.5 * beta0, g0, l13);
  out = detail::add_vi_term(out, -t_qg / detail::c_a, detail::c_a,
                            0.5 * beta0, g0, l23);
  return out;
}

// Same insertion with one common factor (mu_r^2/s)^epsilon removed.
// If raw = J(eps)*(mu_r^2/s)^epsilon, then
//   raw.c2 = J.c2,
//   raw.c1 = J.c1 + J.c2*L,
//   raw.c0 = J.c0 + J.c1*L + J.c2*L^2/2, L=ln(mu_r^2/s).
KOKKOS_INLINE_FUNCTION
Insertion_laurent cs_i_ee3j_factored(double y12, double y13, double y23,
                                     double s, double mu_r, int nf)
{
  const double log_mu2_s = Kokkos::log(mu_r * mu_r / s);
  const Insertion_laurent raw =
      cs_i_ee3j_raw(y12, y13, y23, s, mu_r, nf);
  Insertion_laurent factored;
  factored.c2 = raw.c2;
  factored.c1 = raw.c1 - raw.c2 * log_mu2_s;
  factored.c0 = raw.c0 - raw.c1 * log_mu2_s
                + 0.5 * raw.c2 * log_mu2_s * log_mu2_s;
  return factored;
}

// Sum of squared colour charges, useful as a normalization cross-check.
KOKKOS_INLINE_FUNCTION
double ee3j_sum_colour_charges()
{
  return 2.0 * detail::c_f + detail::c_a;
}

} // namespace pepper::nlo

#endif