/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CURRENT_COMPONENT_H
#define PEPPER_CURRENT_COMPONENT_H

#include "array_layout.h"
#include "math.h"

#include <Kokkos_Core.hpp>

#include <string>
#include <type_traits>
#include <utility>

// Storage of one Lorentz component of the currents of all events in a batch,
// i.e. a table of complex numbers indexed by event and current. The event data
// (src/event_data.h) holds four of these, and all access to the currents goes
// through the members below, such that the storage format can be changed in
// this file alone.
template <typename MemSpace> class Current_component {
public:
  explicit Current_component(const std::string& label)
      : c(Kokkos::ViewAllocateWithoutInitializing(label), 0, 0)
  {
  }

  // Copies the data from another memory space.
  template <typename Other,
            std::enable_if_t<!std::is_same_v<Other, MemSpace>, int> = 0>
  explicit Current_component(const Current_component<Other>& other)
      : c(Kokkos::create_mirror_view_and_copy(MemSpace(), other.c))
  {
  }

  KOKKOS_INLINE_FUNCTION C get(const int& evt, const int& col) const
  {
    return c(evt, col);
  }
  KOKKOS_INLINE_FUNCTION void set(const int& evt, const int& col,
                                  const C& val) const
  {
    c(evt, col) = val;
  }

  void resize(int n_events, int n_columns)
  {
    Kokkos::resize(c, n_events, n_columns);
  }

  template <typename Other>
  void deep_copy_from(const Current_component<Other>& other) const
  {
    Kokkos::deep_copy(c, other.c);
  }

  // Copies the given range [first, second) of columns.
  template <typename Other>
  void deep_copy_columns_from(const Current_component<Other>& other,
                              const std::pair<int, int>& columns) const
  {
    Kokkos::deep_copy(Kokkos::subview(c, Kokkos::ALL, columns),
                      Kokkos::subview(other.c, Kokkos::ALL, columns));
  }

private:
  template <typename> friend class Current_component;

  Kokkos::View<C**, Pepper_array_layout, MemSpace> c;
};

#endif
