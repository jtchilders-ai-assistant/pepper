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

#ifndef PEPPER_RECURSION_H
#define PEPPER_RECURSION_H

#include "math.h"
#include "Kokkos_Core.hpp"
#include "print.h"
#include "sm.h"
#include <memory>

class Event_handle;
class Permutations;
class Helicity_configurations;

// Per-QCD-permutation group of QED permutations, passed by value to the
// fused kernel so all QED permutations of one QCD slot run inside a single
// launch (sequential per thread -> bitwise-identical operation order to
// separate launches, dramatically fewer kernel launches).
struct Fused_qed_group {
  static constexpr int kMaxQed = 16;
  int perm_idx[kMaxQed];
  int final_idx[kMaxQed];
  Ptcl_num pb[kMaxQed];
  int n {0};
  // Global index of the first entry within the QCD group; keeps first_qed
  // semantics correct when a large QED group is chunked into multiple launches.
  int qed_base {0};
};

class BG_recursion {
public:
  BG_recursion();
  ~BG_recursion();
  void prepare(Event_handle&, const Helicity_configurations&,
               const Permutations&,const int& perm_idx) const;
  // Fused reset+prepare+perform+update in a single kernel launch per
  // QCD-permutation group (all QED permutations of the group run sequentially
  // inside the kernel; bitwise identical results, fewer launches).
  void fused_prepare_perform_update(Event_handle&, const Helicity_configurations&,
                                    const Permutations&, int qcd_perm_idx,
                                    const Fused_qed_group& group) const;
  // Reset all currents to zero and mark them for re-calculation.
  void reset_internal_currents(Event_handle&);
  void perform(Event_handle&) const;
  void reset_matrix_elements(Event_handle&, const Helicity_configurations&,
                             int qcd_perm_idx) const;
  void update_matrix_elements(Event_handle&, const Helicity_configurations&,
                              const Permutations&, int perm_idx, int qcd_perm_idx) const;

  void reset_diagnostics() const
  {
    prepare_momenta_duration = 0.0;
    prepare_currents_duration = 0.0;
    reset_internal_currents_duration = 0.0;
    reset_internal_particle_information_duration = 0.0;
    perform_duration = 0.0;
    reset_me_duration = 0.0;
    update_me_duration = 0.0;
  }

private:
  // The neutral gauge boson used to combine lepton-antilepton pairs.
  Ptcl_num active_neutral_gauge_boson;

  mutable double prepare_momenta_duration {0};
  mutable double prepare_currents_duration {0};
  mutable double reset_internal_currents_duration {0};
  mutable double reset_internal_particle_information_duration {0};
  mutable double perform_duration {0};
  mutable double reset_me_duration {0};
  mutable double update_me_duration {0};
};

KOKKOS_INLINE_FUNCTION int index(int k, int l, int n)
{
  const int m = l - k + 1;
  return n * (m - 1) + k - (m * (m - 1)) / 2;
  // Alternate form (with double--int-conversions and double division, and
  // therefore not very efficient):
  // return (m-1)*(n-m/2.) + k;
}

#endif
