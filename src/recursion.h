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
#include "print.h"
#include "sm.h"
#include <memory>

class Event_handle;
class Permutations;
class Helicity_configurations;

// Compact descriptor for one fused BG-recursion launch unit: a contiguous
// range of QED permutations [qed_begin, qed_end) belonging to one QCD
// permutation. The per-permutation final-state index and particle id are
// derived inside the kernel from the (already device-resident) permutation
// view and the event's particle ids, so no per-QED arrays are passed through
// kernel arguments. qed_base preserves the first_qed accumulation semantics
// when a large QED group is split into several descriptors.
struct Fused_qcd_group {
  int qcd_perm_idx {0};
  int qed_begin {0};
  int qed_end {0};
  int qed_base {0};
  double perm_sign {1.0};
};

// All launch units of one batch. kMaxGroups covers the ppeejjj hot channel
// (n_qcd <= 6, one QED chunk each); larger channels fall back to the
// per-group launch path.
struct Fused_qcd_group_set {
  static constexpr int kMaxGroups = 16;
  int n_groups {0};
  Fused_qcd_group groups[kMaxGroups];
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
                                    const Permutations&,
                                    const Fused_qcd_group& group) const;
  // Single-launch variant covering all QCD groups / QED chunks of a batch.
  // The native SYCL path maps (event, group) onto a 2D nd-range, eliminating
  // the per-group launch overhead. Falls back to per-group launches when the
  // native local-recursion path is unavailable or the descriptor set is full.
  void fused_prepare_perform_update_multi(
      Event_handle&, const Helicity_configurations&, const Permutations&,
      const Fused_qcd_group_set& groups) const;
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

inline int index(int k, int l, int n)
{
  const int m = l - k + 1;
  return n * (m - 1) + k - (m * (m - 1)) / 2;
  // Alternate form (with double--int-conversions and double division, and
  // therefore not very efficient):
  // return (m-1)*(n-m/2.) + k;
}

#endif
