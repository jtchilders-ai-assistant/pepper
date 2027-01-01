// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef PEPPER_NLO_DY_REAL_AUDIT_H
#define PEPPER_NLO_DY_REAL_AUDIT_H

#include <string>
#include <vector>

namespace pepper::nlo {

struct Dy_real_audit_result {
  std::vector<double> y_values;
  std::vector<double> qq_soft_rel_diff;
  std::vector<double> qq_collinear_rel_diff;
  std::vector<double> qg_collinear_rel_diff;
  bool ok {false};
};

// Evaluate the exact DY real matrix elements and initial-initial CS dipoles
// on the Kokkos execution space for three one-parameter singular sequences:
//
//   q qbar: soft gluon, x = 1-y, generic emission angle;
//   q qbar: quark-gluon collinear, t = -s*y at x = 0.7;
//   q g:    gluon-quark collinear, u = -s*y at x = 0.7.
//
// Each entry is |R - sum(D)|/R.  A correct subtraction tends to zero as
// y -> 0; the audit also checks that the last point is below 1e-3 and at
// least 20x smaller than the first.
Dy_real_audit_result run_dy_real_audit(
    double s, double alpha_s, const std::vector<double>& y_values);

std::string dy_real_audit_json(const Dy_real_audit_result& result);

} // namespace pepper::nlo

#endif