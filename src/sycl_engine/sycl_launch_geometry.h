#pragma once

// Shared launch-geometry helpers for native per-event SYCL kernels.
//
// One work-item per event with a runtime-chosen work-group size can leave most
// PVC Xe-cores idle for the typical batch_size=1024 case (e.g. four 256-wide
// work-groups). An explicit 64-wide nd-range exposes 16 work-groups for the
// same batch while preserving the one-work-item-per-event mapping and all
// per-event arithmetic. Callers must bounds-check the linear global id.

#include "sycl_context.h"

#include <cstddef>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL
inline sycl::nd_range<1> wg64_nd_range(std::size_t n)
{
  constexpr std::size_t wg = 64;
  const std::size_t groups = (n + wg - 1) / wg;
  return sycl::nd_range<1>(sycl::range<1>(groups * wg),
                           sycl::range<1>(wg));
}
#endif

} // namespace pepper::sycl_engine
