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

#include <Kokkos_Core.hpp>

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

// Exact massless e+e- -> q qbar g real-emission kernel R and the two
// final-final Catani-Seymour dipoles D_qg,qbar + D_qbar g,q, in units of
// B*alpha_s/(2*pi).  The invariants are y=s_qg/s and y'=s_qbarg/s with
// y+y'<=1, so x_q=1-y', x_qbar=1-y and x_g=y+y'.  Both R and D are
// evaluated explicitly (not through a pre-cancelled analytic shortcut), so
// that the subtracted integrand is manifestly the physical R-D.
KOKKOS_INLINE_FUNCTION
void ee2j_real_and_dipoles(double y, double yp, double& r, double& d)
{
  constexpr double c_f = 4.0 / 3.0;
  const double x_q = 1.0 - yp;
  const double x_qbar = 1.0 - y;
  const double x_g = y + yp;
  const double z_q = (1.0 - x_g) / x_qbar;
  const double z_qbar = (1.0 - x_g) / x_q;
  r = c_f * (x_q * x_q + x_qbar * x_qbar)
      / ((1.0 - x_q) * (1.0 - x_qbar));
  const double d_q = c_f / y * (2.0 / x_g - 1.0 - z_q);
  const double d_qbar = c_f / yp * (2.0 / x_g - 1.0 - z_qbar);
  d = d_q + d_qbar;
}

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