/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PERMUTATION_H
#define PEPPER_PERMUTATION_H

#include "pepper/config.h"

#include <numeric>
#include <vector>
#include "Kokkos_Core.hpp"

class Flavour_process;

class Permutations {

public:
  Permutations(const Flavour_process&);
  int get(int perm_idx, int inner_idx) const
  {
    return permutations[_perm_size * perm_idx + inner_idx];
  }
  int get_qcd(int qcd_perm_idx, int inner_idx) const
  {
    return get(get_index_for_qcd_permutation_group(qcd_perm_idx), inner_idx);
  }
  int get_final(int perm_idx) const
  {
    // With our conventions, the index of the "final" current is not affected
    // by permutations.
    return get(perm_idx, 0);
  }
  double sign(int perm_idx) const { return signs[perm_idx]; }
  const std::vector<int>& get() const { return permutations; }
  int n() const { return n_perm; }
  int size() const { return n_perm; }
  int n_qcd() const { return n_qcdperm; }
  int n_qed(int qcd_idx) const { return qed_permutation_counts[qcd_idx]; }
  int perm_size() const { return _perm_size; }

  // return QCD permutation for a mapped flavour channel, swapping permutation
  // indizes for flavour lines that are conjugated in the mapped channel
  std::vector<int> mapped_qcd_permutation_for_flavour_process(
      const Flavour_process&, int flav_channel, int perm_idx) const;

  const Kokkos::View<int*>& h_or_d() const { return d_permutations; };

  // Auxiliary-photon slots for the combined gamma/Z computation.
  // fill_aux_slot_row gives a permutation's slot row (one entry per internal
  // current index, -1 = no slot) and returns its slot count; n_aux is the
  // largest such count, i.e. the number of aux "twin" currents to reserve.
  // See event_data::auxiliary_photon_current_idx.
  int n_aux() const { return n_aux_; }
  int fill_aux_slot_row(int perm_idx, std::vector<int>& row) const;

private:
  // Cache the lepton content per particle index and compute n_aux_ from the
  // permutations and flavours.
  void configure_aux_slots(const Flavour_process&);
  // qcd_sign is the QCD-sector (spinor-swap) sign of this Melia permutation; the
  // routines multiply in any identical-lepton antisymmetrisation sign and push
  // one entry to `signs` per generated ordering.
  void append_full_permutations_for_melia_permuation(
      const Flavour_process&, const std::vector<int>& melia_perm, int qcd_sign);
  // Di-boson (multi lepton pair) variant, e.g. e+ e- mu+ mu-.
  void append_full_permutations_for_melia_permuation_multi_pair(
      const Flavour_process&, const std::vector<int>& melia_perm, int qcd_sign);
  int get_index_for_qcd_permutation_group(int qcd_perm_idx) const
  {
    // find first permutation index of the permutations
    // associated with the requested QCD permutation
    return std::accumulate(qed_permutation_counts.begin(),
                           qed_permutation_counts.begin() + qcd_perm_idx, 0);
  }
  int n_perm {0};
  int n_qcdperm {0};
  int _perm_size {0};
  int n_aux_ {0};
  std::vector<int> qed_permutation_counts;
  std::vector<int> permutations;
  std::vector<double> signs;
  // Charged-lepton content per (all-outgoing) particle index: 0 for
  // non-leptons, else the signed generation (+|flavour| for antileptons); used
  // by fill_aux_slot_row.
  std::vector<int> lepton_generations;

  Kokkos::View<int*> d_permutations;
};

std::vector<int> flavour_base_dyck(const Flavour_process&,
                                   const std::vector<int>& perm_from_base_dyck);

#endif
