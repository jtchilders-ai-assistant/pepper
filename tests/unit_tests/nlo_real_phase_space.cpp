// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/nlo/real_phase_space.h"

#include <Kokkos_Core.hpp>

#include <cmath>

namespace {

using pepper::nlo::Four_momentum;
using pepper::nlo::Real3_phase_space_point;

void check_close(double actual, double expected, double tolerance = 1e-12)
{
  DOCTEST_CHECK(std::abs(actual - expected) <=
                tolerance * (1.0 + std::abs(expected)));
}

} // namespace

DOCTEST_TEST_CASE("massless 3-body phase space: exact invariants and weight")
{
  constexpr double s {91.1876 * 91.1876};
  Real3_phase_space_point point;
  DOCTEST_REQUIRE(pepper::nlo::massless_3body_from_y(s, 0.2, 0.3, point));

  check_close(point.y12, 0.2);
  check_close(point.y23, 0.3);
  check_close(point.y13, 0.5);
  check_close(point.p[0].invariant_mass_squared(), 0.0);
}

DOCTEST_TEST_CASE("massless 3-body phase space: simplex and momentum map")
{
  constexpr double s {200.0 * 200.0};
  Real3_phase_space_point point;
  DOCTEST_REQUIRE(pepper::nlo::massless_3body_from_y(s, 0.2, 0.3, point));

  const Four_momentum total {point.p[0].e + point.p[1].e + point.p[2].e,
                             point.p[0].px + point.p[1].px + point.p[2].px,
                             point.p[0].py + point.p[1].py + point.p[2].py,
                             point.p[0].pz + point.p[1].pz + point.p[2].pz};
  check_close(total.e, std::sqrt(s));
  check_close(total.px, 0.0);
  check_close(total.py, 0.0);
  check_close(total.pz, 0.0);
  for (const auto& p : point.p)
    check_close(p.invariant_mass_squared(), 0.0);

  check_close(point.p[0].invariant_mass_squared(point.p[1]) / s, 0.2);
  check_close(point.p[0].invariant_mass_squared(point.p[2]) / s, 0.5);
  check_close(point.p[1].invariant_mass_squared(point.p[2]) / s, 0.3);
  check_close(point.weight,
              s / (256.0 * pepper::nlo::detail::pi *
                   pepper::nlo::detail::pi * pepper::nlo::detail::pi));
  check_close(pepper::nlo::massless_3body_jacobian_y(s),
              2.0 * pepper::nlo::massless_3body_flat_weight(s));
  check_close(pepper::nlo::massless_3body_phase_space_volume(s),
              pepper::nlo::massless_3body_flat_weight(s));

  // Invalid simplex points and zero-energy corners carry no weight.
  DOCTEST_CHECK_FALSE(
      pepper::nlo::massless_3body_from_y(s, -0.1, 0.3, point));
  DOCTEST_CHECK(point.weight == 0.0);
  DOCTEST_CHECK_FALSE(
      pepper::nlo::massless_3body_from_y(s, 0.8, 0.3, point));
  DOCTEST_CHECK(point.weight == 0.0);
}

DOCTEST_TEST_CASE("massless 3-body phase space: simplex integration measure")
{
  constexpr int n {512};
  double sum_one {0.0};
  double sum_y12_squared {0.0};
  for (int i {0}; i < n; ++i) {
    for (int j {0}; j < n; ++j) {
      double y12 {0.0};
      double y23 {0.0};
      double y13 {0.0};
      pepper::nlo::sample_y_simplex((i + 0.5) / n, (j + 0.5) / n, y12,
                                    y23, y13);
      sum_one += 1.0;
      sum_y12_squared += y12 * y12;
      check_close(y12 + y13 + y23, 1.0);
    }
  }
  const double samples {static_cast<double>(n) * n};
  const double mean_one {sum_one / samples};
  const double mean_y12_squared {sum_y12_squared / samples};
  // The simplex map has dy_12 dy_23 = du_1 du_2 / 2 and the simplex area
  // is 1/2.  For a Dirichlet(1,1,1) distribution E[y_i^2] = 1/6.
  check_close(0.5 * mean_one, 0.5);
  check_close(0.5 * mean_y12_squared, 1.0 / 12.0, 1e-5);
}

DOCTEST_TEST_CASE("massless 3-body phase space: Kokkos device kernel")
{
  constexpr int n {128};
  Kokkos::View<double*> error {"nlo_real_ps_error", n};
  Kokkos::parallel_for(
      "nlo_real_phase_space_check", n, KOKKOS_LAMBDA(const int i) {
        const double u1 {(i + 0.5) / n};
        const double u2 {((i * 37) % n + 0.5) / n};
        const auto point = pepper::nlo::sample_massless_3body(
            4.0e4, u1, u2, 0.37, 0.21, 0.63);
        const auto& p = point.p;
        const double residual =
            Kokkos::abs(p[0].invariant_mass_squared(p[1]) / 4.0e4 -
                        point.y12) +
            Kokkos::abs(p[0].invariant_mass_squared(p[2]) / 4.0e4 -
                        point.y13) +
            Kokkos::abs(p[1].invariant_mass_squared(p[2]) / 4.0e4 -
                        point.y23) +
            Kokkos::abs(p[0].invariant_mass_squared() / 4.0e4) +
            Kokkos::abs(p[1].invariant_mass_squared() / 4.0e4) +
            Kokkos::abs(p[2].invariant_mass_squared() / 4.0e4);
        error(i) = point.weight > 0.0 ? residual : 1.0;
      });
  const auto host_error = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace {}, error);
  for (int i {0}; i < n; ++i)
    DOCTEST_CHECK(host_error(i) < 1e-12);
}