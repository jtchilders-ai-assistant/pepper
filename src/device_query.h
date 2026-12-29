// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Pepper contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Lightweight "are we running on a GPU?" query with no runtime dependency in
// native SYCL builds. Pepper uses this to pick GPU-appropriate defaults
// (batch size, external Cone-Chili warning) without querying the legacy
// runtime directly.

#ifndef PEPPER_DEVICE_QUERY_H
#define PEPPER_DEVICE_QUERY_H

#include "sycl_engine/sycl_context.h"

#if PEPPER_HAS_NATIVE_SYCL

inline bool pepper_running_on_gpu()
{
  try {
    return !sycl::device::get_devices(sycl::info::device_type::gpu).empty();
  } catch (const sycl::exception&) {
    return false;
  } catch (...) {
    return false;
  }
}

#else // !PEPPER_HAS_NATIVE_SYCL

#include "kokkos.h"

inline bool pepper_running_on_gpu()
{
  return Pepper_kokkos::device_id() != -1;
}

#endif

#endif // PEPPER_DEVICE_QUERY_H
