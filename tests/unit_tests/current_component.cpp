// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/current_component.h"

namespace {

using Host_component = Current_component<Kokkos::HostSpace>;

// A second memory-space type that is still host-accessible. Copies between
// Current_component<HostSpace> and this type take the same code paths as the
// host/device copies of GPU builds, which host-only builds would otherwise
// never compile or run.
using Other_space =
    Kokkos::Device<Kokkos::DefaultHostExecutionSpace, Kokkos::HostSpace>;
using Other_component = Current_component<Other_space>;

C value(int evt, int col) { return C {evt + 0.25, -10.0 * col - 0.5}; }

constexpr int n_events {7};
constexpr int n_columns {5};

template <typename Component> void fill(const Component& c)
{
  for (int evt {0}; evt < n_events; ++evt)
    for (int col {0}; col < n_columns; ++col)
      c.set(evt, col, value(evt, col));
}

template <typename Component> bool holds_values(const Component& c)
{
  for (int evt {0}; evt < n_events; ++evt)
    for (int col {0}; col < n_columns; ++col)
      if (!(c.get(evt, col) == value(evt, col)))
        return false;
  return true;
}

} // namespace

DOCTEST_TEST_CASE("Current_component element access and resizing")
{
  Host_component c {"c"};
  c.resize(n_events, n_columns);
  fill(c);
  DOCTEST_CHECK(holds_values(c));

  // Growing keeps the existing elements.
  c.resize(n_events, n_columns + 2);
  DOCTEST_CHECK(holds_values(c));
}

DOCTEST_TEST_CASE("Current_component copies between memory spaces")
{
  Host_component a {"a"};
  a.resize(n_events, n_columns);
  fill(a);

  const Other_component b {a};
  DOCTEST_CHECK(holds_values(b));

  Host_component full {"full"};
  full.resize(n_events, n_columns);
  full.deep_copy_from(b);
  DOCTEST_CHECK(holds_values(full));

  // Only the columns [1, 3) are copied.
  Host_component part {"part"};
  part.resize(n_events, n_columns);
  for (int evt {0}; evt < n_events; ++evt)
    for (int col {0}; col < n_columns; ++col)
      part.set(evt, col, C {0.0, 0.0});
  part.deep_copy_columns_from(b, {1, 3});
  for (int evt {0}; evt < n_events; ++evt) {
    for (int col {0}; col < n_columns; ++col) {
      const C expected {(col >= 1 && col < 3) ? value(evt, col) : C {0.0, 0.0}};
      DOCTEST_CHECK(part.get(evt, col) == expected);
    }
  }
}
