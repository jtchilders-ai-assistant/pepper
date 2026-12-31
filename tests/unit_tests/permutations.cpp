// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include "doctest.h"

#include "src/permutations.h"

#include "src/flavour_process.h"
#include "src/flavour_process_spec.h"
#include "src/sm.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

void check_permutation(const std::string& proc_str,
                       const std::vector<int>& expected)
{
  const Flavour_process_spec spec {proc_str};
  const Flavour_process proc {spec};
  const Permutations perm {proc};
  DOCTEST_CHECK(perm.get() == expected);
}

DOCTEST_TEST_CASE("Melia permutations")
{
  check_permutation("d u -> d u",
                    {2, 0, 3, 1});
  check_permutation("d d -> d d",
                    {2, 0, 3, 1,
                     2, 1, 3, 0});
  check_permutation("d u -> g d u s sb",
                    {3, 0, 2, 4, 1, 5, 6,
                     3, 0, 2, 5, 6, 4, 1,
                     3, 0, 4, 2, 1, 5, 6,
                     3, 0, 5, 2, 6, 4, 1,
                     3, 0, 4, 1, 2, 5, 6,
                     3, 0, 5, 6, 2, 4, 1,
                     3, 0, 4, 1, 5, 2, 6,
                     3, 0, 5, 6, 4, 2, 1,
                     3, 0, 4, 1, 5, 6, 2,
                     3, 0, 5, 6, 4, 1, 2,
                     3, 0, 2, 4, 5, 6, 1,
                     3, 0, 2, 5, 4, 1, 6,
                     3, 0, 4, 2, 5, 6, 1,
                     3, 0, 5, 2, 4, 1, 6,
                     3, 0, 4, 5, 2, 6, 1,
                     3, 0, 5, 4, 2, 1, 6,
                     3, 0, 4, 5, 6, 2, 1,
                     3, 0, 5, 4, 1, 2, 6,
                     3, 0, 4, 5, 6, 1, 2,
                     3, 0, 5, 4, 1, 6, 2});
  check_permutation("g g -> g g g",
                    {0, 1, 2, 3, 4,
                     0, 1, 3, 2, 4,
                     0, 2, 1, 3, 4,
                     0, 3, 1, 2, 4,
                     0, 2, 3, 1, 4,
                     0, 3, 2, 1, 4});
}

// A flavor channel must be a consistent relabelling of its base channel,
// optionally with all quarks conjugated; the color flows of such channels are
// tested in colour_flows.cpp. Partially conjugated channels are rejected.
DOCTEST_TEST_CASE("Flavor channels must be mappable")
{
  Flavour_process proc {Flavour_process_spec {"g d -> d u ub"}};
  DOCTEST_CHECK_NOTHROW(
      proc.add_flavour_channel(Flavour_process_spec {"g s -> s c cb"}));
  DOCTEST_CHECK_NOTHROW(
      proc.add_flavour_channel(Flavour_process_spec {"g db -> db ub u"}));
  for (const std::string channel :
       {"g ub -> d db ub", "g db -> u db ub", "d g -> d u ub"})
    DOCTEST_CHECK_THROWS_AS(
        proc.add_flavour_channel(Flavour_process_spec {channel}),
        std::invalid_argument);

  Flavour_process four_quarks {Flavour_process_spec {"u ub -> d db s sb"}};
  DOCTEST_CHECK_THROWS_AS(four_quarks.add_flavour_channel(
                              Flavour_process_spec {"ub u -> d db sb s"}),
                          std::invalid_argument);
}

// Validate Permutations::fill_aux_slot_row: recompute each permutation's
// neutral-boson-capable current ranges independently; the slot row must number
// exactly those with distinct slots in [0, n_capable) and -1 elsewhere. n_aux
// must be the largest per-permutation count: 3 for eemumu (two leaf pairs plus
// the dressed 4-lepton boson), 4 for eeee (plus the crossed middle pair),
// independent of the jet multiplicity.
DOCTEST_TEST_CASE("Auxiliary photon slot rows")
{
  for (const bool eeee : {false, true}) {
    for (int n_jets {0}; n_jets <= 2; ++n_jets) {
      std::string proc_str {eeee ? "d db -> e+ e- e+ e-"
                                 : "d db -> e+ e- mu+ mu-"};
      for (int j {0}; j < n_jets; ++j)
        proc_str += " g";
      DOCTEST_CAPTURE(proc_str);
      const Flavour_process_spec spec {proc_str};
      const Flavour_process proc {spec};
      const Permutations perm {proc};

      const int n_ptcl {perm.perm_size()};
      const int n_real {n_ptcl * (n_ptcl - 1) / 2};
      const auto& perms {perm.get()};
      const int n_perms {static_cast<int>(perms.size()) / n_ptcl};
      auto current_index = [n_ptcl](int k, int m) {
        return n_ptcl * m + k - (m + 1) * m / 2;
      };

      int max_slots_per_perm {0};
      for (int p {0}; p < n_perms; ++p) {
        // Recompute this permutation's capable ranges (contiguous charged
        // leptons, each generation balanced).
        std::vector<int> capable;
        for (int m {1}; m < n_ptcl; ++m) {
          for (int k {0}; k < n_ptcl - m - 1; ++k) {
            bool all_leptons {true};
            std::map<int, int> gen_balance;
            for (int pos {k}; pos <= k + m; ++pos) {
              const Ptcl_num f {
                  proc.particle_all_outgoing(perms[p * n_ptcl + pos + 1])};
              if (!is_charged_lepton(f)) {
                all_leptons = false;
                break;
              }
              gen_balance[std::abs(f)] += is_antiparticle(f) ? 1 : -1;
            }
            if (!all_leptons)
              continue;
            bool balanced {true};
            for (const auto& [gen, bal] : gen_balance)
              if (bal != 0)
                balanced = false;
            if (balanced)
              capable.push_back(current_index(k, m));
          }
        }
        max_slots_per_perm =
            std::max(max_slots_per_perm, static_cast<int>(capable.size()));

        std::vector<int> row;
        const int n_slots {perm.fill_aux_slot_row(p, row)};
        DOCTEST_REQUIRE(static_cast<int>(row.size()) == n_real);
        DOCTEST_CHECK(n_slots == static_cast<int>(capable.size()));
        std::vector<bool> slot_used(capable.size(), false);
        for (int c {0}; c < n_real; ++c) {
          const int slot {row[c]};
          const bool is_capable {std::find(capable.begin(), capable.end(),
                                           c) != capable.end()};
          if (!is_capable) {
            DOCTEST_CHECK(slot == -1);
            continue;
          }
          DOCTEST_REQUIRE(slot >= 0);
          DOCTEST_REQUIRE(slot < static_cast<int>(capable.size()));
          DOCTEST_CHECK(!slot_used[slot]);
          slot_used[slot] = true;
        }
      }
      DOCTEST_CHECK(perm.n_aux() == max_slots_per_perm);
      DOCTEST_CHECK(perm.n_aux() == (eeee ? 4 : 3));
    }
  }
}
