// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Exact massless three-parton kinematics for e+ e- -> q qbar g.
//
// Convention: p[0], p[1] are the incoming e-, e+ and p[2], p[3], p[4]
// are the outgoing q, qbar, g.  The reduced invariants are
//
//   y12 = (p[2]+p[3])^2/s,  y13 = (p[2]+p[4])^2/s,
//   y23 = (p[3]+p[4])^2/s,  s = (p[0]+p[1])^2.
//
// For massless final-state partons y12+y13+y23 = 1.  The generator below
// uses the standard centre-of-mass-frame parametrization (see e.g. the
// three-body phase space in PDG), with q along +z and qbar in the x-z plane.

#ifndef PEPPER_NLO_EE3J_KINEMATICS_H
#define PEPPER_NLO_EE3J_KINEMATICS_H

#include <algorithm>
#include <array>
#include <cmath>

namespace pepper::nlo {

struct Four_vector {
  double e {0.0};
  double x {0.0};
  double y {0.0};
  double z {0.0};
};

inline Four_vector operator+(const Four_vector& a, const Four_vector& b)
{
  return {a.e + b.e, a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Four_vector operator-(const Four_vector& a, const Four_vector& b)
{
  return {a.e - b.e, a.x - b.x, a.y - b.y, a.z - b.z};
}

inline double minkowski_dot(const Four_vector& a, const Four_vector& b)
{
  return a.e * b.e - a.x * b.x - a.y * b.y - a.z * b.z;
}

inline double invariant_mass2(const Four_vector& a)
{
  return minkowski_dot(a, a);
}

struct EE3J_point {
  // p[0],p[1]: e-,e+; p[2],p[3],p[4]: q,qbar,g
  std::array<Four_vector, 5> p {};

  double s() const
  {
    const Four_vector q {p[0] + p[1]};
    return invariant_mass2(q);
  }

  double y12() const
  {
    return 2.0 * minkowski_dot(p[2], p[3]) / s();
  }
  double y13() const
  {
    return 2.0 * minkowski_dot(p[2], p[4]) / s();
  }
  double y23() const
  {
    return 2.0 * minkowski_dot(p[3], p[4]) / s();
  }
};

// Construct an exact massless 3-body point in the e+e- centre-of-mass frame.
// The three reduced invariants must be non-negative and sum to one.
inline EE3J_point make_ee3j_point(double s, double y12, double y13, double y23)
{
  const double roots = std::sqrt(s);
  const double e3 = 0.5 * roots * (1.0 - y23);
  const double e4 = 0.5 * roots * (1.0 - y13);
  const double e5 = 0.5 * roots * (1.0 - y12);

  const double c34 = 1.0 - s * y12 / (2.0 * e3 * e4);
  const double s34 = std::sqrt((1.0 - c34) * (1.0 + c34));

  EE3J_point point;
  point.p[0] = {0.5 * roots, 0.0, 0.0, 0.5 * roots};
  point.p[1] = {0.5 * roots, 0.0, 0.0, -0.5 * roots};
  point.p[2] = {e3, 0.0, 0.0, e3};
  point.p[3] = {e4, e4 * s34, 0.0, e4 * c34};
  // Impose exact three-momentum conservation.  Its energy then follows
  // from the on-shell condition; the tiny round-off difference is removed
  // by using the analytic energy here.
  point.p[4] = {e5,
                -(point.p[2].x + point.p[3].x),
                -(point.p[2].y + point.p[3].y),
                -(point.p[2].z + point.p[3].z)};
  return point;
}

struct Kinematics_check {
  bool ok {false};
  double s {0.0};
  double y12 {0.0};
  double y13 {0.0};
  double y23 {0.0};
  double y_sum_error {0.0};
  double max_mass2_error {0.0};
  double max_momentum_error {0.0};
};

// Validate a point, including points supplied by the operator through the
// pepper_nlo_check JSON interface.  The absolute tolerance is scaled by s
// for dimensionful checks.
inline Kinematics_check check_ee3j_point(const EE3J_point& point,
                                         double rel_tol = 1.e-10)
{
  Kinematics_check result;
  result.s = point.s();
  result.y12 = point.y12();
  result.y13 = point.y13();
  result.y23 = point.y23();
  result.y_sum_error = result.y12 + result.y13 + result.y23 - 1.0;

  const Four_vector sum_in {point.p[0] + point.p[1]};
  const Four_vector sum_out {point.p[2] + point.p[3] + point.p[4]};
  const Four_vector imbalance {sum_in - sum_out};
  const double scale = std::sqrt(std::abs(result.s));
  result.max_momentum_error =
      std::max(std::abs(imbalance.e),
               std::max(std::abs(imbalance.x),
                        std::max(std::abs(imbalance.y), std::abs(imbalance.z)))) /
      scale;

  for (const Four_vector& momentum : point.p)
    result.max_mass2_error =
        std::max(result.max_mass2_error,
                 std::abs(invariant_mass2(momentum)) / std::abs(result.s));

  result.ok = result.s > 0.0 && result.y12 >= -rel_tol
              && result.y13 >= -rel_tol && result.y23 >= -rel_tol
              && std::abs(result.y_sum_error) < rel_tol
              && result.max_mass2_error < rel_tol
              && result.max_momentum_error < rel_tol;
  return result;
}

} // namespace pepper::nlo

#endif