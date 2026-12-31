/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_ARRAY_LAYOUT_H
#define PEPPER_ARRAY_LAYOUT_H

#include <Kokkos_Core.hpp>

#include <type_traits>

// Array layout of Pepper's event-data views (src/event_data.h).
//
// By default, this is Kokkos::DefaultExecutionSpace::array_layout:
// On CUDA/HIP it is LayoutLeft (the event index is stride-1) and
// LayoutRight on the host backends (the particle index is stride-1).
// Configuring with -DPEPPER_HOST_LAYOUT_LEFT=ON selects LayoutLeft on host
// backends as well, which makes consecutive events contiguous in memory, as
// needed for cross-event SIMD. Device backends keep their default layout
// either way.
#ifdef PEPPER_HOST_LAYOUT_LEFT
inline constexpr bool pepper_host_layout_left {
    std::is_same_v<Kokkos::DefaultExecutionSpace,
                   Kokkos::DefaultHostExecutionSpace>};
#else
inline constexpr bool pepper_host_layout_left {false};
#endif

using Pepper_array_layout =
    std::conditional_t<pepper_host_layout_left, Kokkos::LayoutLeft,
                       Kokkos::DefaultExecutionSpace::array_layout>;

#endif
