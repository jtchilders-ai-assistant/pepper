// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Initial-initial Catani-Seymour real-emission subtraction for Drell-Yan
// production of a vector boson V (decaying leptonically) plus one massless
// coloured parton:
//
//   q qbar -> V g      and      q g -> V q   (g qbar is charge-conjugate).
//
// The functions in this header are the exact tree-level real matrix elements
// and the corresponding initial-initial CS dipoles, normalised to the
// q qbar -> V Born matrix element B(q^2) evaluated at the *reduced* invariant
// q^2.  They are deliberately differential in the real-emission invariants so
// that an NLO integrator can form R - sum(D) point by point before integrating
// the three-body phase space.  No K-factor or inclusive approximation is used.
//
// Kinematics (all partons massless, q = p_a + p_b - k):
//
//   s   = (p_a+p_b)^2,   t = (p_a-k)^2,   u = (p_b-k)^2,
//   q^2 = s+t+u = x s,   x = q^2/s.
//
// For q qbar -> V g:
//
//   R_qq/B(q^2) = 8 pi alpha_s C_F
//                 * ((q^2-t)^2 + (q^2-u)^2) / (q^2 t u).
//
// The two initial-initial dipoles (gluon emitted from either incoming leg)
// are, with P_qq(x) = (1+x^2)/(1-x),
//
//   D_q/B(q^2)   = 8 pi alpha_s C_F * (1/x) P_qq(x) / (-t),
//   D_qbar/B(q^2)= 8 pi alpha_s C_F * (1/x) P_qq(x) / (-u).
//
// For q g -> V q (k is the final quark):
//
//   R_qg/B(q^2) = 8 pi alpha_s T_R
//                 * ((q^2-u)^2 + (q^2-s)^2) / (s (-u) q^2),
//
//   D_g/B(q^2)  = 8 pi alpha_s T_R * (1/x) P_qg(x) / (-u),
//   P_qg(x)     = x^2 + (1-x)^2.
//
// The 1/x factors are the initial-state dipole flux/phase-space factors.  In
// the soft-gluon limit (x -> 1) R_qq -> D_q + D_qbar, and in either collinear
// limit (t -> 0 or u -> 0) R_qq -> the corresponding single dipole.  For the
// qg channel R_qg -> D_g when the final quark becomes collinear with the
// incoming gluon (u -> 0).  The accompanying real-dy-audit mode and unit test
// check these limits numerically.
//
// The qg expression follows by crossing from q qbar -> V g; the colour average
// of the qg initial state is included in the T_R normalisation relative to
// the q qbar Born term.  The g qbar channel is identical.

#ifndef PEPPER_NLO_DY_REAL_SUBTRACTION_H
#define PEPPER_NLO_DY_REAL_SUBTRACTION_H

#include <Kokkos_Core.hpp>

namespace pepper::nlo {

constexpr double dy_pi = 3.141592653589793238462643383279502884;
constexpr double dy_c_f = 4.0 / 3.0;
constexpr double dy_t_r = 0.5;

struct Dy_real_point {
  double s {0.0};
  double q2 {0.0};
  double t {0.0};
  double u {0.0};
  double x {0.0};  // q2/s
};

// Exact 2 -> 2 kinematics with a massless emitted parton k and a vector boson
// of invariant mass squared q2 = x*s.  cos_theta is the angle of k relative
// to p_a in the partonic centre-of-mass frame.
KOKKOS_INLINE_FUNCTION
Dy_real_point make_dy_real_point(double s, double x, double cos_theta)
{
  Dy_real_point p;
  p.s = s;
  p.x = x;
  p.q2 = x * s;
  const double a = 0.5 * s * (1.0 - x);
  p.t = -a * (1.0 - cos_theta);
  p.u = -a * (1.0 + cos_theta);
  return p;
}

KOKKOS_INLINE_FUNCTION
Dy_real_point make_dy_real_point_from_tu(double s, double t, double u)
{
  Dy_real_point p;
  p.s = s;
  p.t = t;
  p.u = u;
  p.q2 = s + t + u;
  p.x = p.q2 / s;
  return p;
}

struct Dy_real_weights {
  double real {0.0};
  double dipole_a {0.0};
  double dipole_b {0.0};
  double dipole_sum {0.0};
};

// q qbar -> V g.  dipole_a is the initial-quark emitter, dipole_b the
// initial-antiquark emitter.
KOKKOS_INLINE_FUNCTION
Dy_real_weights dy_qq_real_weights(const Dy_real_point& p, double alpha_s)
{
  const double pref = 8.0 * dy_pi * alpha_s * dy_c_f;
  const double x = p.x;
  const double n = (p.q2 - p.t) * (p.q2 - p.t)
                   + (p.q2 - p.u) * (p.q2 - p.u);
  Dy_real_weights w;
  w.real = pref * n / (p.q2 * p.t * p.u);
  const double kernel = (1.0 / x) * (1.0 + x * x) / (1.0 - x);
  w.dipole_a = pref * kernel / (-p.t);
  w.dipole_b = pref * kernel / (-p.u);
  w.dipole_sum = w.dipole_a + w.dipole_b;
  return w;
}

// q g -> V q.  dipole_a is the initial-gluon emitter (the only singular
// initial-initial dipole in this channel); dipole_b is zero.
KOKKOS_INLINE_FUNCTION
Dy_real_weights dy_qg_real_weights(const Dy_real_point& p, double alpha_s)
{
  const double pref = 8.0 * dy_pi * alpha_s * dy_t_r;
  const double x = p.x;
  const double n = (p.q2 - p.u) * (p.q2 - p.u)
                   + (p.q2 - p.s) * (p.q2 - p.s);
  Dy_real_weights w;
  w.real = pref * n / (p.s * (-p.u) * p.q2);
  const double kernel = (1.0 / x) * (x * x + (1.0 - x) * (1.0 - x));
  w.dipole_a = pref * kernel / (-p.u);
  w.dipole_b = 0.0;
  w.dipole_sum = w.dipole_a;
  return w;
}

} // namespace pepper::nlo

#endif