/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_NLO_DY_SPLITTING_KERNELS_GPU_H
#define PEPPER_NLO_DY_SPLITTING_KERNELS_GPU_H

#include <string>

namespace pepper::nlo {

struct Splitting_gpu_result {
  double qq_number_err;
  double quark_momentum_err;
  double gluon_momentum_err;
  double p_qg_moment;
  bool passed;
};

Splitting_gpu_result evaluate_splitting_gpu_selftest();
std::string splitting_gpu_result_json(const Splitting_gpu_result& result);

} // namespace pepper::nlo

#endif