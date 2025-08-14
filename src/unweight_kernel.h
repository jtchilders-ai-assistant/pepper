/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef GENERATOR_KERNEL_H
#define GENERATOR_KERNEL_H

#include "event_handle.h"
#include "kernel_macros.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION void unweight_kernel(const event_data& evt, int i,
                                          double w_max)
{
  if (evt.w(i) == 0.0) {
    return;
  }
  double rel_w {evt.w(i) * evt.ps_bias(i) / w_max};
  double sign {rel_w < 0.0 ? -1.0 : 1.0};
  rel_w = std::abs(rel_w);
  if (rel_w > 1.0)
    evt.record_overweight(rel_w);
  if (evt.r_unweighting(i) < rel_w) {
    evt.w(i) = sign * std::max(1.0, rel_w) * w_max / evt.ps_bias(i);
  }
  else {
    evt.w(i) = 0.0;
  }
}
DEFINE_CUDA_KERNEL_NARGS_1(unweight_kernel, double, w_max);

#endif
