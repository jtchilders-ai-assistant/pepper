/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side analytic checks for the GPU-callable DGLAP splitting kernels.
 * Built unconditionally in the CPU build slot, and intentionally free of
 * Kokkos so that it can also be compiled and run on a login/CPU node with
 * plain C++17.
 */

#include "dy_splitting_kernels.h"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

struct Constant {
  double value;
  double operator()(double) const { return value; }
};

struct Linear {
  double operator()(double z) const { return z; }
};

int failures = 0;

void check_close(const char* label, double got, double expected, double tol)
{
  const double err = std::abs(got - expected);
  const bool ok = err <= tol;
  std::cout << label << ": got=" << std::setprecision(17) << got
            << " expected=" << expected << " abs_err=" << err
            << (ok ? " OK" : " FAIL") << '\n';
  if (!ok)
    ++failures;
}

} // namespace

int main()
{
  using namespace pepper::nlo::dglap;

  constexpr double z = 0.25;
  check_close("P_qg(1/4)", p_qg(z), 5.0 / 16.0, 2e-16);
  check_close("P_gq(1/4)", p_gq(z), 25.0 / 3.0, 2e-15);

  const Constant one{1.0};
  const Linear ztest{};
  constexpr int nf = 5;

  check_close("int P_qq (quark number)", p_qq_convolution(one, 0.0), 0.0,
              2e-15);
  check_close("int z P_qq", p_qq_convolution(ztest, 0.0), -16.0 / 9.0,
              2e-15);
  check_close("int z P_gq", p_gq_convolution(ztest, 0.0), 16.0 / 9.0,
              2e-15);
  check_close("int z P_qg", p_qg_convolution(ztest, 0.0), 1.0 / 6.0,
              2e-16);
  check_close("int z P_gg (nf=5)", p_gg_convolution(ztest, 0.0, nf),
              -5.0 / 3.0, 2e-15);

  check_close("quark momentum sum rule",
              p_qq_convolution(ztest, 0.0) + p_gq_convolution(ztest, 0.0),
              0.0, 4e-15);
  check_close("gluon momentum sum rule (nf=5)",
              p_gg_convolution(ztest, 0.0, nf) +
                  2.0 * nf * p_qg_convolution(ztest, 0.0),
              0.0, 4e-15);

  const double x = 0.5;
  const double p_qg_x = t_r * (1.0 - x * x * x +
                              (1.0 - x) * (1.0 - x) * (1.0 - x)) /
                        3.0;
  check_close("int_x^1 P_qg, x=1/2", p_qg_convolution(one, x), p_qg_x,
              2e-16);
  const double p_gq_x =
      c_f * (1.0 - x + (1.0 - x) * (1.0 - x) * (1.0 - x) / 3.0);
  check_close("int_x^1 z P_gq, x=1/2", p_gq_convolution(ztest, x), p_gq_x,
              3e-15);

  std::cout << "splitting-kernel failures: " << failures << '\n';
  return failures == 0 ? 0 : 1;
}