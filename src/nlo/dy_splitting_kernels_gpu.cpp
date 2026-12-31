/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * GPU execution checks for the DGLAP splitting kernels.  The qcdloop
 * self-test mode of pepper_nlo_check calls this function, so the normal
 * nlo-gpu-smoke and nlo-verify-physics recipes exercise the kernels on a
 * PVC tile without any additional custom recipe.
 */

#include "dy_splitting_kernels.h"
#include "dy_splitting_kernels_gpu.h"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <string>

namespace pepper::nlo {

namespace {

struct Device_constant {
  double value;
  KOKKOS_INLINE_FUNCTION double operator()(double) const { return value; }
};

struct Device_linear {
  KOKKOS_INLINE_FUNCTION double operator()(double z) const { return z; }
};

std::string fmt(double x)
{
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", x);
  return buf;
}

} // namespace

Splitting_gpu_result evaluate_splitting_gpu_selftest()
{
  Kokkos::View<double*> out_d("splitting_selftest", 4);
  Kokkos::parallel_for(
      "pepper_nlo_splitting_selftest", 1, KOKKOS_LAMBDA(int) {
        using namespace pepper::nlo::dglap;
        const Device_constant one{1.0};
        const Device_linear z{};
        constexpr int nf = 5;
        const double pqq = pepper::nlo::dglap::p_qq_convolution(z, 0.0);
        const double pgq = pepper::nlo::dglap::p_gq_convolution(z, 0.0);
        const double pqg = pepper::nlo::dglap::p_qg_convolution(z, 0.0);
        const double pgg =
            pepper::nlo::dglap::p_gg_convolution(z, 0.0, nf);
        out_d(0) = pepper::nlo::dglap::p_qq_convolution(one, 0.0);
        out_d(1) = pqq + pgq;
        out_d(2) = pgg + 2.0 * nf * pqg;
        out_d(3) = pqg;
      });
  Kokkos::fence();
  auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_d);

  Splitting_gpu_result r{};
  r.qq_number_err = std::abs(out(0));
  r.quark_momentum_err = std::abs(out(1));
  r.gluon_momentum_err = std::abs(out(2));
  r.p_qg_moment = out(3);
  const double p_qg_err = std::abs(r.p_qg_moment - 1.0 / 6.0);
  constexpr double tol = 1e-12;
  r.passed = r.qq_number_err < tol && r.quark_momentum_err < tol &&
             r.gluon_momentum_err < tol && p_qg_err < tol &&
             std::isfinite(r.p_qg_moment);
  return r;
}

std::string splitting_gpu_result_json(const Splitting_gpu_result& r)
{
  return std::string{"{\"qq_number_err\": "} + fmt(r.qq_number_err) +
         ", \"quark_momentum_err\": " + fmt(r.quark_momentum_err) +
         ", \"gluon_momentum_err\": " + fmt(r.gluon_momentum_err) +
         ", \"p_qg_moment\": " + fmt(r.p_qg_moment) +
         ", \"passed\": " + (r.passed ? "true" : "false") + "}";
}

} // namespace pepper::nlo