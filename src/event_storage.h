/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Pepper swarm
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Central storage primitives for Event_data.
 *
 * All event arrays are LayoutLeft-compatible views with explicit memory-space
 * selection.  Keeping their type, allocation, mirroring and elementwise
 * min/max operations in this one header makes the storage backend swappable
 * without touching the physics accessors in event_data.h.
 */

#ifndef PEPPER_EVENT_STORAGE_H
#define PEPPER_EVENT_STORAGE_H

#include <Kokkos_Core.hpp>

#include <cstddef>

// Backend-neutral aliases.  Phase 1 keeps the legacy view type as the storage
// backend, but all Event_data allocation/mirroring/fill traffic now goes
// through this header so the backend can be swapped in one place once the
// remaining event consumers move to native SYCL USM views.
template <typename T, typename MemSpace>
using Event_view =
    Kokkos::View<T, Kokkos::DefaultExecutionSpace::array_layout, MemSpace>;

using Event_view_alloc = Kokkos::ViewAllocateWithoutInitializing;

template <typename View>
View make_event_view(const char* label)
{
  return View(label);
}

template <typename View>
View make_event_view(Event_view_alloc alloc, std::size_t n)
{
  return View(alloc, n);
}

template <typename View>
View make_event_view(Event_view_alloc alloc, std::size_t n0, std::size_t n1)
{
  return View(alloc, n0, n1);
}

template <typename View>
auto event_mirror_view(const View& view)
{
  return Kokkos::create_mirror_view(view);
}

template <typename MemSpace, typename View>
auto event_mirror_copy(const View& view)
{
  return Kokkos::create_mirror_view_and_copy(MemSpace(), view);
}

template <typename View, typename Value>
void event_fill(View& view, const Value& value)
{
  Kokkos::deep_copy(view, value);
}

#endif