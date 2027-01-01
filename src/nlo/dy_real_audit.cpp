// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "dy_real_audit.h"

#include "dy_real_subtraction.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace pepper::nlo {
namespace {

std::string fmt(double x)
{
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", x);
  return std::string(buf);
}

std::string json_array(const std::vector<double>& values)
{
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += fmt(values[i]);
  }
  out += "]";
  return out;
}

KOKKOS_INLINE_FUNCTION
double relative_difference(const Dy_real_weights& w)
{
  return Kokkos::fabs(w.real - w.dipole_sum) / w.real;
}

} // namespace

Dy_real_audit_result run_dy_real_audit(
    double s, double alpha_s, const std::vector<double>& y_values)
{
  const int n = static_cast<int>(y_values.size());
  Kokkos::View<double*> y_view("dy_real_y", n);
  Kokkos::View<double*> qq_soft("dy_real_qq_soft", n);
  Kokkos::View<double*> qq_coll("dy_real_qq_collinear", n);
  Kokkos::View<double*> qg_coll("dy_real_qg_collinear", n);

  auto h_y = Kokkos::create_mirror_view(y_view);
  for (int i = 0; i < n; ++i)
    h_y(i) = y_values[i];
  Kokkos::deep_copy(y_view, h_y);

  Kokkos::parallel_for(
      "pepper_dy_real_audit", n, KOKKOS_LAMBDA(const int i) {
        const double y = y_view(i);

        // Soft q qbar -> V g: x = 1-y, away from the collinear directions.
        const Dy_real_point soft =
            make_dy_real_point(s, 1.0 - y, 0.3);
        qq_soft(i) = relative_difference(dy_qq_real_weights(soft, alpha_s));

        // q qbar -> V g with t = -s*y and q2 = 0.7 s.  Then u = q2-s-t.
        const double x = 0.7;
        const double t = -s * y;
        const double u = -s * (1.0 - x) - t;
        const Dy_real_point qq_point =
            make_dy_real_point_from_tu(s, t, u);
        qq_coll(i) = relative_difference(dy_qq_real_weights(qq_point, alpha_s));

        // q g -> V q with u = -s*y and the same reduced invariant.
        const double u_qg = -s * y;
        const double t_qg = -s * (1.0 - x) - u_qg;
        const Dy_real_point qg_point =
            make_dy_real_point_from_tu(s, t_qg, u_qg);
        qg_coll(i) = relative_difference(dy_qg_real_weights(qg_point, alpha_s));
      });
  Kokkos::fence();

  auto h_qq_soft = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qq_soft);
  auto h_qq_coll = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qq_coll);
  auto h_qg_coll = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qg_coll);

  Dy_real_audit_result result;
  result.y_values = y_values;
  result.qq_soft_rel_diff.reserve(n);
  result.qq_collinear_rel_diff.reserve(n);
  result.qg_collinear_rel_diff.reserve(n);
  for (int i = 0; i < n; ++i) {
    result.qq_soft_rel_diff.push_back(h_qq_soft(i));
    result.qq_collinear_rel_diff.push_back(h_qq_coll(i));
    result.qg_collinear_rel_diff.push_back(h_qg_coll(i));
  }

  auto passes = [](const std::vector<double>& r) {
    if (r.size() < 3)
      return false;
    for (double v : r)
      if (!(v >= 0.0) || !std::isfinite(v))
        return false;
    return r.back() < 1.e-3 && r.back() < 0.05 * r.front();
  };
  result.ok = passes(result.qq_soft_rel_diff)
              && passes(result.qq_collinear_rel_diff)
              && passes(result.qg_collinear_rel_diff);
  return result;
}

std::string dy_real_audit_json(const Dy_real_audit_result& result)
{
  return "{\"y_values\": " + json_array(result.y_values)
         + ", \"qq_soft_rel_diff\": "
         + json_array(result.qq_soft_rel_diff)
         + ", \"qq_collinear_rel_diff\": "
         + json_array(result.qq_collinear_rel_diff)
         + ", \"qg_collinear_rel_diff\": "
         + json_array(result.qg_collinear_rel_diff)
         + ", \"ok\": " + (result.ok ? "true" : "false") + "}";
}

} // namespace pepper::nlo