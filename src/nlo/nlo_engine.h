// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Inclusive NLO building blocks for e+e- -> q qbar (Tier 1).
//
// The virtual interference is evaluated with qcdloop-kokkos (BB + TR) on the
// Kokkos execution space.  The real-emission correction is the integral of
// the Catani-Seymour dipole-subtracted e+e- -> q qbar g matrix element; the
// pointwise R-D expression below follows from the standard final-final
// dipoles and is integrated numerically on the Kokkos execution space.

#ifndef PEPPER_NLO_ENGINE_H
#define PEPPER_NLO_ENGINE_H

#include <string>

namespace pepper::nlo {

struct Ee2jViResult {
  double born {1.0}; // all other entries are normalized to the Born weight
  double v_eps2 {0.0};
  double v_eps1 {0.0};
  double v_fin {0.0};
  double i_eps2 {0.0};
  double i_eps1 {0.0};
  double i_fin {0.0};
  double vi_fin {0.0};
  double rel_pole_err_eps2 {0.0};
  double rel_pole_err_eps1 {0.0};
};

// Evaluate B, V(eps) (qcdloop-kokkos BB+TR) and the Catani-Seymour
// final-final I(eps) for e+e- -> d dbar.  All V/I entries are normalized to
// `born = 1`; `s` and `mu_r` are in GeV^2 and GeV, respectively.
Ee2jViResult evaluate_ee2j_vi(double s, double mu_r, double alpha_s);

// Integral of R-D over the complete massless 3-parton phase space,
// normalized to the Born weight.  This is a genuine Catani-Seymour
// subtraction integral, not an NLO K-factor parameterization.
double ee2j_real_correction(double alpha_s);

// Return the multiplicative weight correction for the requested [nlo] mode:
// born -> 1, vi -> 1+(V+I)/B, real -> 1+(R-D)/B,
// full -> 1+(V+I)/B+(R-D)/B.
double ee2j_weight_factor(double s, double mu_r, double alpha_s,
                          const std::string& mode);

} // namespace pepper::nlo

#endif