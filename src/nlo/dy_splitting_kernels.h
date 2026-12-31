/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * GPU-callable unpolarised DGLAP splitting kernels and Mellin
 * plus-distribution convolutions needed by the initial-state collinear
 * counterterms of NLO Drell-Yan.
 *
 * This file deliberately contains only the universal, scheme-independent
 * splitting functions.  The finite Catani-Seymour K-counterterms and the
 * process-dependent PDF/luminosity factors belong to the Tier-2 integration
 * and are not implemented here.
 *
 * Conventions (CDR, MS-bar):
 *   P_qg(z) = T_R [z^2 + (1-z)^2]
 *   P_gq(z) = C_F [1 + (1-z)^2] / z
 *   P_qq(z) = C_F [(1+z^2)/(1-z)_+ + 3/2 delta(1-z)]
 *   P_gg(z) = 2 C_A [z/(1-z)_+ + (1-z)/z + z(1-z)]
 *             + beta_0(nf)/2 delta(1-z)
 * where 1/(1-z)_+ acts on a test function phi as
 *   int_0^1 dz phi(z)/(1-z)_+
 *     = int_0^1 dz [phi(z)-phi(1)]/(1-z).
 * The convolution routines below evaluate int_x^1 dz P_ab(z) phi(z), with
 * the plus distribution correctly restricted to z in [x,1].
 *
 * Define PEPPER_NLO_SPLITTING_HOST_ONLY before including this header to use
 * the same formulas in a plain C++17 host translation unit (used by the
 * independent unit test, which must also run on CPU-only build slots).
 */

#ifndef PEPPER_NLO_DY_SPLITTING_KERNELS_H
#define PEPPER_NLO_DY_SPLITTING_KERNELS_H

#include <cmath>

#ifndef PEPPER_NLO_SPLITTING_HOST_ONLY
#include <Kokkos_Core.hpp>
#define PEPPER_NLO_SPLITTING_HD KOKKOS_INLINE_FUNCTION
#else
#define PEPPER_NLO_SPLITTING_HD inline
#endif

namespace pepper::nlo::dglap {

inline constexpr double c_f = 4.0 / 3.0;
inline constexpr double c_a = 3.0;
inline constexpr double t_r = 0.5;

PEPPER_NLO_SPLITTING_HD constexpr double beta0(int nf)
{
  return 11.0 * c_a / 3.0 - 4.0 * t_r * nf / 3.0;
}

// Non-plus-regularised splitting functions.  P_qq and the soft part of
// P_gg must be used through their convolution routines below.
PEPPER_NLO_SPLITTING_HD double p_qg(double z)
{
  const double omz = 1.0 - z;
  return t_r * (z * z + omz * omz);
}

PEPPER_NLO_SPLITTING_HD double p_gq(double z)
{
  const double omz = 1.0 - z;
  return c_f * (1.0 + omz * omz) / z;
}

namespace detail {

// Four-point Gauss-Legendre quadrature integrates polynomials through
// degree seven exactly.  All integrands here are polynomial after the
// plus-prescription subtraction (for polynomial test functions), so this
// avoids both endpoint singularities and quadrature-noise floor.
PEPPER_NLO_SPLITTING_HD constexpr double gl_x1()
{
  return 0.339981043584856264802665759103244687;
}
PEPPER_NLO_SPLITTING_HD constexpr double gl_x2()
{
  return 0.861136311594052575223946488892809505;
}
PEPPER_NLO_SPLITTING_HD constexpr double gl_w1()
{
  return 0.652145154862546142626936050778000000;
}
PEPPER_NLO_SPLITTING_HD constexpr double gl_w2()
{
  return 0.347854845137453857373063949222000000;
}

template <class F>
PEPPER_NLO_SPLITTING_HD double gauss4(const F& f, double a, double b)
{
  const double half = 0.5 * (b - a);
  const double mid = 0.5 * (a + b);
  const double d1 = half * gl_x1();
  const double d2 = half * gl_x2();
  return half * (gl_w1() * (f(mid - d1) + f(mid + d1)) +
                 gl_w2() * (f(mid - d2) + f(mid + d2)));
}

template <class F>
PEPPER_NLO_SPLITTING_HD double log1p(const F& f)
{
#ifdef PEPPER_NLO_SPLITTING_HOST_ONLY
  return std::log1p(f);
#else
  return Kokkos::log1p(f);
#endif
}

// Eight-panel Gauss-Legendre integration on a finite interval.
template <class F>
PEPPER_NLO_SPLITTING_HD double gauss4_panels(const F& f, double a, double b)
{
  // Eight panels keep the smooth 1/z and 1/(1-z) remainders accurate at
  // close to double precision while staying branch-free on the device.
  constexpr int panels = 8;
  const double step = (b - a) / panels;
  double sum = 0.0;
  for (int k = 0; k < panels; ++k)
    sum += gauss4(f, a + k * step, a + (k + 1) * step);
  return sum;
}

// int_x^1 dz g(z)/(1-z)_+, for 0 <= x < 1.
template <class F>
struct Subtract_at_one {
  F f;
  double f1;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    return (f(z) - f1) / (1.0 - z);
  }
};

template <class F>
PEPPER_NLO_SPLITTING_HD double plus_one_minus(const F& g, double x)
{
  const double g1 = g(1.0);
  // The tail comes from the theta(z-x) test function in the definition of
  // the plus distribution; log1p preserves accuracy as x -> 0.
  return gauss4_panels(Subtract_at_one<F>{g, g1}, x, 1.0) + g1 * log1p(-x);
}

template <class F>
struct Multiply_1_plus_z2 {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    return (1.0 + z * z) * f(z);
  }
};

template <class F>
struct Multiply_z {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const { return z * f(z); }
};

template <class F>
struct Pqg_times {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    const double omz = 1.0 - z;
    return t_r * (z * z + omz * omz) * f(z);
  }
};

template <class F>
struct Pgq_times {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    const double omz = 1.0 - z;
    return c_f * (1.0 + omz * omz) * f(z) / z;
  }
};

template <class F>
struct Gg_regular_1 {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    return (1.0 - z) * f(z) / z;
  }
};

template <class F>
struct Gg_regular_2 {
  F f;
  PEPPER_NLO_SPLITTING_HD double operator()(double z) const
  {
    return z * (1.0 - z) * f(z);
  }
};

} // namespace detail

// Mellin convolution int_x^1 dz P_qq(z) phi(z).
template <class F>
PEPPER_NLO_SPLITTING_HD double p_qq_convolution(const F& phi, double x)
{
  return c_f * (detail::plus_one_minus(
                    detail::Multiply_1_plus_z2<F>{phi}, x) +
                1.5 * phi(1.0));
}

// Mellin convolution int_x^1 dz P_qg(z) phi(z).
template <class F>
PEPPER_NLO_SPLITTING_HD double p_qg_convolution(const F& phi, double x)
{
  return detail::gauss4_panels(detail::Pqg_times<F>{phi}, x, 1.0);
}

// Mellin convolution int_x^1 dz P_gq(z) phi(z).
template <class F>
PEPPER_NLO_SPLITTING_HD double p_gq_convolution(const F& phi, double x)
{
  return detail::gauss4_panels(detail::Pgq_times<F>{phi}, x, 1.0);
}

// Mellin convolution int_x^1 dz P_gg(z) phi(z).
template <class F>
PEPPER_NLO_SPLITTING_HD double p_gg_convolution(const F& phi, double x, int nf)
{
  const double soft = detail::plus_one_minus(detail::Multiply_z<F>{phi}, x);
  const double reg1 =
      detail::gauss4_panels(detail::Gg_regular_1<F>{phi}, x, 1.0);
  const double reg2 =
      detail::gauss4_panels(detail::Gg_regular_2<F>{phi}, x, 1.0);
  return 2.0 * c_a * (soft + reg1 + reg2) + 0.5 * beta0(nf) * phi(1.0);
}

} // namespace pepper::nlo::dglap

#endif