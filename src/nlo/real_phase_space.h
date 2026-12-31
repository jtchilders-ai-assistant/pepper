// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef PEPPER_NLO_REAL_PHASE_SPACE_H
#define PEPPER_NLO_REAL_PHASE_SPACE_H

#include <Kokkos_Core.hpp>

#include <cmath>

namespace pepper::nlo {

//! Massless four-momentum with the metric (+,-,-,-).
struct Four_momentum {
  double e {0.0};
  double px {0.0};
  double py {0.0};
  double pz {0.0};

  KOKKOS_INLINE_FUNCTION
  double dot(const Four_momentum& other) const
  {
    return e * other.e - px * other.px - py * other.py - pz * other.pz;
  }

  KOKKOS_INLINE_FUNCTION
  double invariant_mass_squared() const
  {
    return dot(*this);
  }

  KOKKOS_INLINE_FUNCTION
  double invariant_mass_squared(const Four_momentum& other) const
  {
    return 2.0 * dot(other);
  }
};

//! A massless three-parton final state in the partonic centre-of-mass frame.
//!
//! The invariants are y_ij = s_ij / s with s_12 + s_13 + s_23 = s.  The
//! `weight` is the constant Monte-Carlo weight for a uniform sampling of the
//! (y_12,y_23) triangle: dPhi_3 = s/(128 pi^3) dy_12 dy_23 and the triangle
//! has area 1/2, hence weight = s/(256 pi^3).
struct Real3_phase_space_point {
  Four_momentum p[3];
  double y12 {0.0};
  double y13 {0.0};
  double y23 {0.0};
  double weight {0.0};
};

namespace detail {

constexpr double pi {3.14159265358979323846264338327950288};

KOKKOS_INLINE_FUNCTION
double clamp_unit_interval(double value)
{
  return value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

KOKKOS_INLINE_FUNCTION
void rotate_around_z(Four_momentum& p, double cosine, double sine)
{
  const double px {p.px};
  p.px = cosine * px - sine * p.py;
  p.py = sine * px + cosine * p.py;
}

KOKKOS_INLINE_FUNCTION
void rotate_around_y(Four_momentum& p, double cosine, double sine)
{
  const double pz {p.pz};
  p.pz = cosine * pz - sine * p.px;
  p.px = sine * pz + cosine * p.px;
}

} // namespace detail

//! Constant dPhi_3 Monte-Carlo weight for uniform (y_12,y_23) sampling.
KOKKOS_INLINE_FUNCTION
double massless_3body_flat_weight(double s)
{
  return s / (256.0 * detail::pi * detail::pi * detail::pi);
}

//! Integrated massless 3-body phase-space volume Phi_3 = s/(256 pi^3).
//! This host-side entry point is also used to keep a compiled symbol in
//! pepperlib when the header-only device kernels are not instantiated.
double massless_3body_phase_space_volume(double s);

//! Jacobian with dPhi_3 = jacobian_y(s) dy_12 dy_23 on the simplex
//! y_12,y_23 >= 0, y_12+y_23 <= 1.
KOKKOS_INLINE_FUNCTION
double massless_3body_jacobian_y(double s)
{
  return s / (128.0 * detail::pi * detail::pi * detail::pi);
}

//! Map two independent unit-interval random numbers to the uniform simplex
//! y_12,y_23 >= 0, y_12+y_23 <= 1.  The Jacobian
//! |d(y_12,y_23)/d(u_1,u_2)| = 1/2 is constant.
KOKKOS_INLINE_FUNCTION
void sample_y_simplex(double u1, double u2, double& y12, double& y23,
                      double& y13)
{
  const double a {Kokkos::sqrt(detail::clamp_unit_interval(u1))};
  const double b {detail::clamp_unit_interval(u2)};
  y12 = 1.0 - a;
  y23 = a * (1.0 - b);
  y13 = a * b;
}

//! Construct an exact massless 3-body point from invariants.  p[0], p[1],
//! p[2] can be assigned to q, qbar, g (or any other massless partons).  The
//! orientation is fixed with p[2] along +z and p[0] in the x-z plane; overall
//! rotations do not change the invariants or the weight.
//!
//! Returns false for points outside the physical simplex or on a zero-energy
//! boundary, where the phase-space measure vanishes.
KOKKOS_INLINE_FUNCTION
bool massless_3body_from_y(double s, double y12_in, double y23_in,
                           Real3_phase_space_point& point)
{
  point = Real3_phase_space_point {};
  const double y13_in {1.0 - y12_in - y23_in};
  if (!(s > 0.0) || y12_in < 0.0 || y23_in < 0.0 || y13_in < 0.0)
    return false;

  const double root_s {Kokkos::sqrt(s)};
  const double x1 {1.0 - y23_in};
  const double x2 {1.0 - y13_in};
  const double x3 {1.0 - y12_in};
  if (!(x1 > 0.0 && x2 > 0.0 && x3 > 0.0))
    return false;

  const double e1 {0.5 * root_s * x1};
  const double e2 {0.5 * root_s * x2};
  const double e3 {0.5 * root_s * x3};
  const double denominator {2.0 * e1 * e3};
  if (!(denominator > 0.0))
    return false;

  double cos13 {(e2 * e2 - e1 * e1 - e3 * e3) / denominator};
  cos13 = cos13 < -1.0 ? -1.0 : (cos13 > 1.0 ? 1.0 : cos13);
  const double sin13 {Kokkos::sqrt(Kokkos::max(0.0, 1.0 - cos13 * cos13))};

  point.p[0] = Four_momentum {e1, e1 * sin13, 0.0, e1 * cos13};
  point.p[2] = Four_momentum {e3, 0.0, 0.0, e3};
  point.p[1] = Four_momentum {e2, -point.p[0].px - point.p[2].px,
                              -point.p[0].py - point.p[2].py,
                              -point.p[0].pz - point.p[2].pz};
  point.y12 = y12_in;
  point.y23 = y23_in;
  point.y13 = y13_in;
  point.weight = massless_3body_flat_weight(s);
  return true;
}

//! Sample a complete, uniformly oriented massless 3-body phase-space point.
//! The five random numbers describe the two shape variables, the polar and
//! azimuthal orientation of p[2], and a rotation of the event plane around
//! p[2].  Invalid boundary points get weight zero.
KOKKOS_INLINE_FUNCTION
Real3_phase_space_point sample_massless_3body(
    double s, double u_shape_1, double u_shape_2, double u_cos_theta,
    double u_phi, double u_event_plane)
{
  double y12 {0.0};
  double y23 {0.0};
  double y13 {0.0};
  sample_y_simplex(u_shape_1, u_shape_2, y12, y23, y13);
  Real3_phase_space_point point;
  if (!massless_3body_from_y(s, y12, y23, point))
    return point;

  const double cos_theta {
      2.0 * detail::clamp_unit_interval(u_cos_theta) - 1.0};
  const double sin_theta {
      Kokkos::sqrt(Kokkos::max(0.0, 1.0 - cos_theta * cos_theta))};
  const double phi {2.0 * detail::pi *
                    detail::clamp_unit_interval(u_phi)};
  const double chi {2.0 * detail::pi *
                    detail::clamp_unit_interval(u_event_plane)};
  const double cos_phi {Kokkos::cos(phi)};
  const double sin_phi {Kokkos::sin(phi)};
  const double cos_chi {Kokkos::cos(chi)};
  const double sin_chi {Kokkos::sin(chi)};

  for (int i {0}; i < 3; ++i) {
    detail::rotate_around_z(point.p[i], cos_chi, sin_chi);
    detail::rotate_around_y(point.p[i], cos_theta, sin_theta);
    detail::rotate_around_z(point.p[i], cos_phi, sin_phi);
  }
  return point;
}

} // namespace pepper::nlo

#endif