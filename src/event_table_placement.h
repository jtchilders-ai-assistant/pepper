/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_EVENT_TABLE_PLACEMENT_H
#define PEPPER_EVENT_TABLE_PLACEMENT_H

#include <cstddef>
#include <vector>

// Placement of the momentum and current tables of SIMD builds. With
// LayoutLeft, a SIMD group touches one cache line per column of every table.
// The plan pads the rows and staggers the table starts so that these lines
// spread evenly over the L1 sets instead of evicting each other.

// The L1 data cache, as far as the virtual address of a line decides its set.
struct L1_data_cache {
  // Bytes per cache line.
  int line_size;
  // Number of sets whose index lies within the page offset.
  int n_sets;
};

// The host's line size (64 bytes if unknown) and the sets within one page.
L1_data_cache host_l1_data_cache();

// Transparent huge page size in bytes; 0 if unavailable, above 2 MiB or set
// to never.
std::size_t host_huge_page_size();

// Advises transparent huge pages for the memory, which must be aligned to a
// nonzero host_huge_page_size(). Warns once and returns false on failure.
bool advise_huge_pages(void* address, std::size_t n_bytes);

struct Event_table_placement {
  // Number of rows of each table: at least the number of events, rounded up
  // so that columns start at cache lines and hold whole SIMD groups.
  int n_rows;
  // Start of each table, in doubles from a multiple of line_size * n_sets.
  std::vector<std::size_t> offsets;
  // Memory the tables span, in doubles, including the gaps between them.
  std::size_t size;
};

// Plans tables with the given numbers of columns, for n_events.
Event_table_placement
plan_event_table_placement(int n_events, const std::vector<int>& n_columns,
                           const L1_data_cache&);

// The largest number of lines of one SIMD group that share an L1 set.
int max_lines_per_set(int n_rows, const std::vector<int>& n_columns,
                      const std::vector<std::size_t>& offsets,
                      const L1_data_cache&);

#endif
