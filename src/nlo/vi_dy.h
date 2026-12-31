/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_NLO_VI_DY_H
#define PEPPER_NLO_VI_DY_H

#include <string>

namespace pepper::nlo {

// Born-normalised virtual + initial-initial Catani-Seymour insertion
// operator for d dbar -> e+ e- (Drell-Yan), CDR, MS-bar.
//
// V is evaluated from the qcdloop-kokkos scalar integrals BB and TR on the
// device.  I is the exact initial-initial CS insertion operator
//   I = B * (alpha_s/2pi) C_F (mu_r^2/s)^eps
//       * [2/eps^2 + 3/eps + 10 - pi^2],
// with B = 1 (the result is normalised to the Born term).
struct ViDyResult {
  double born;
  double v_eps2, v_eps1, v_fin;
  double i_eps2, i_eps1, i_fin;
  double vi_fin;
  double rel_pole_err_eps2, rel_pole_err_eps1;
};

ViDyResult evaluate_vi_dy(double s, double mu_r, double alpha_s);

// Serialise with the exact schema required by the operator's
// nlo-verify-physics recipe (pepper_nlo_check --mode vi-dy).
std::string vi_dy_json(const ViDyResult& r);

} // namespace pepper::nlo

#endif
