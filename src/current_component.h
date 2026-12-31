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
//
// By default, the table is a single view of complex numbers, with the real and
// imaginary part of each element next to each other. Builds with
// PEPPER_SIMD_ENABLED instead store the real and imaginary parts in two
// separate views ("split" format). With the event index stride-1, a SIMD load
// then fetches the real (or imaginary) parts of consecutive events directly,
// instead of having to de-interleave them. On GPUs the split format is slower,
// which is why it is restricted to SIMD builds.
#ifdef PEPPER_SIMD_ENABLED

template <typename MemSpace> class Current_component {
public:
  static constexpr bool is_split {true};
  using Part_view = Kokkos::View<double**, Pepper_array_layout, MemSpace>;

  explicit Current_component(const std::string& label)
      : _re(Kokkos::ViewAllocateWithoutInitializing(label + "r"), 0, 0),
        _im(Kokkos::ViewAllocateWithoutInitializing(label + "i"), 0, 0)
  {
  }

  // Copies the data from another memory space.
  template <typename Other,
            std::enable_if_t<!std::is_same_v<Other, MemSpace>, int> = 0>
  explicit Current_component(const Current_component<Other>& other)
      : _re(Kokkos::create_mirror_view_and_copy(MemSpace(), other._re)),
        _im(Kokkos::create_mirror_view_and_copy(MemSpace(), other._im))
  {
  }

  KOKKOS_INLINE_FUNCTION C get(const int& evt, const int& col) const
  {
    return C {_re(evt, col), _im(evt, col)};
  }
  KOKKOS_INLINE_FUNCTION void set(const int& evt, const int& col,
                                  const C& val) const
  {
    _re(evt, col) = val.real();
    _im(evt, col) = val.imag();
  }

  // The real and imaginary parts, for vectorized access.
  KOKKOS_INLINE_FUNCTION const Part_view& re() const { return _re; }
  KOKKOS_INLINE_FUNCTION const Part_view& im() const { return _im; }

  void resize(int n_events, int n_columns)
  {
    Kokkos::resize(_re, n_events, n_columns);
    Kokkos::resize(_im, n_events, n_columns);
  }

  // Stores the table in memory allocated by the caller. Used when assigning
  // memory addresses manually for L1 cache optimizations.
  void place(double* re, double* im, int n_events, int n_columns)
  {
    _re = Part_view(re, n_events, n_columns);
    _im = Part_view(im, n_events, n_columns);
  }

  template <typename Other>
  void deep_copy_from(const Current_component<Other>& other) const
  {
    Kokkos::deep_copy(_re, other._re);
    Kokkos::deep_copy(_im, other._im);
  }

  // Copies the given range [first, second) of columns.
  template <typename Other>
  void deep_copy_columns_from(const Current_component<Other>& other,
                              const std::pair<int, int>& columns) const
  {
    Kokkos::deep_copy(Kokkos::subview(_re, Kokkos::ALL, columns),
                      Kokkos::subview(other._re, Kokkos::ALL, columns));
    Kokkos::deep_copy(Kokkos::subview(_im, Kokkos::ALL, columns),
                      Kokkos::subview(other._im, Kokkos::ALL, columns));
  }

private:
  template <typename> friend class Current_component;

  Part_view _re;
  Part_view _im;
};

#else

template <typename MemSpace> class Current_component {
public:
  static constexpr bool is_split {false};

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

#endif
