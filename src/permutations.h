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

  // Compact auxiliary-photon-current slot for each internal current index (or -1
  // if that index is never a neutral boson). Used by the combined gamma/Z
  // computation so that the auxiliary photon "twin" currents only occupy
  // n_aux slots (one per neutral-boson-capable current) instead of one per
  // current. See event_data::auxiliary_photon_current_idx.
  int n_aux() const { return n_aux_; }
  const std::vector<int>& aux_slot_map() const { return aux_slot_map_host; }

private:
  // Fill aux_slot_map_host / n_aux_ from the permutations and flavours.
  void compute_aux_slot_map(const Flavour_process&);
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
  std::vector<int> aux_slot_map_host;

  Kokkos::View<int*> d_permutations;
};

std::vector<int> flavour_base_dyck(const Flavour_process&,
                                   const std::vector<int>& perm_from_base_dyck);

#endif
