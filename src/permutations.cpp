// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "permutations.h"

#include "flavour_process.h"
#include "math.h"
#include "melia_dyck_permutator.h"
#include "melia_dyck_words.h"
#include "print.h"
#include "sm.h"

#include <algorithm>
#include <cassert>
#include <map>
#include <numeric>
#include <stack>

Permutations::Permutations(const Flavour_process& proc):
    _perm_size {proc.n_ptcl()},
    d_permutations(Kokkos::ViewAllocateWithoutInitializing("d_permutations"),0)
{
  Melia_dyck_words dyck_words {proc};

  // number of elements for a given Melia permutation (= number of QCD
  // particles)
  const int melia_perm_size {proc.n_qcd()};

  // Calculate the lower limit for the number of Melia QCD permutations.
  int symm_fac = 1;
  for (const auto& [key, value] : proc.quark_pair_counts())
    symm_fac *= factorial(value);
  n_qcdperm =
      factorial(melia_perm_size - 2) / factorial(proc.n_quark_pairs()) * symm_fac;

  // We do not know a priori how many permutations we will have in the end (we
  // did not come up with a formula that also takes into account the QED
  // insertions correctly). But let's at least reserve a lower limit.
  permutations.reserve(n_qcdperm * dyck_words()[0].size());
  signs.reserve(n_qcdperm);

  // Actual number of (QCD) permutations
  int qcd_perm_count {0};

  // Iterate dyck words, as a first step to find all permutations required by
  // the Melia basis.
  for (const auto& dyck_array : dyck_words()) {
    auto base_to_current_dyck_perm = dyck_words.from_base_perm(dyck_array);
    // Permute flavoured dyck word accordingly
    std::vector<Ptcl_num> flavour_dyck_array(melia_perm_size, -1);
    for (int i {0}; i < melia_perm_size; ++i) {
      flavour_dyck_array[base_to_current_dyck_perm[i]] =
          dyck_words.flavoured_base()[i];
    }
    // Now iterate over permutations within each dyck word. With that, all QCD
    // permutations required by the Melia basis will be processed.
    Melia_dyck_permutator dyck_permutator {melia_perm_size, proc.n_quark_pairs(),
                                           dyck_array, flavour_dyck_array};
    do {
      const auto quark_pair_and_gluon_perm = dyck_permutator.current();
      const auto melia_perm =
          concat_perms(dyck_words.proc_to_base_perm(),
                       base_to_current_dyck_perm, quark_pair_and_gluon_perm);

      // Calculate the QCD-sector sign for this Melia permutation, relative to the
      // ordering of the base Dyck word (spinor swaps only). Any additional sign
      // from the QED sector -- the antisymmetrisation between identical leptons,
      // e.g. in ZZ -> e+ e- e+ e- -- is folded in per QED insertion by the
      // append routines below, so `signs` now holds one entry per full
      // permutation rather than one per Melia (QCD) permutation.
      std::vector<int> combined(melia_perm_size, -1);
      for (int i(0); i < melia_perm_size; ++i) {
        combined[quark_pair_and_gluon_perm[base_to_current_dyck_perm[i]]] = i;
      }
      int nswaps = 0;
      while (true) {
        int rswaps = 0;
        int tswaps = 0;
        for (int id(0); id < melia_perm_size - 1; ++id) {
          if (combined[id] > combined[id + 1]) {
            std::swap(combined[id], combined[id + 1]);
            tswaps++;
            if (dyck_words.base()[combined[id]] != GLUON &&
                dyck_words.base()[combined[id + 1]] != GLUON)
              rswaps++; // only add sign for spinor swap
          }
        }
        if (tswaps == 0)
          break;
        else
          nswaps += rswaps;
      }
      const int qcd_sign {1 - 2 * (nswaps % 2)};

      // Now, given the Melia QCD permutation, append the permutations of all
      // particles corresponding to it, including non-coloured particles.
      append_full_permutations_for_melia_permuation(proc, melia_perm, qcd_sign);
      ++qcd_perm_count;
    } while (dyck_permutator.advance());
  } // end permutation loop
  n_qcdperm = qcd_perm_count;

  Kokkos::resize(d_permutations,permutations.size());
  Kokkos::View<int*,Kokkos::HostSpace> h_p(&permutations[0],permutations.size());
  Kokkos::deep_copy(d_permutations,h_p);

  configure_aux_slots(proc);
}

void Permutations::configure_aux_slots(const Flavour_process& proc)
{
  // Cache the charged-lepton content per (all-outgoing) particle index for the
  // per-permutation slot-row computation below: 0 for non-leptons, else the
  // signed generation (+|flavour| for antileptons, -|flavour| for leptons).
  lepton_generations.resize(proc.n_ptcl());
  for (int i {0}; i < proc.n_ptcl(); ++i) {
    const Ptcl_num f {proc.particle_all_outgoing(i)};
    lepton_generations[i] =
        is_charged_lepton(f) ? (is_antiparticle(f) ? std::abs(f) : -std::abs(f))
                             : 0;
  }

  // n_aux is the largest per-permutation slot count (e.g. 3 for two
  // distinct-flavour lepton pairs, 4 for same-flavour eeee, 1 for a single
  // pair) -- the number of auxiliary photon currents that must be reserved.
  const int n_perms {static_cast<int>(permutations.size()) / _perm_size};
  n_aux_ = 0;
  std::vector<int> row;
  for (int p {0}; p < n_perms; ++p)
    n_aux_ = std::max(n_aux_, fill_aux_slot_row(p, row));
}

int Permutations::fill_aux_slot_row(int perm_idx, std::vector<int>& row) const
{
  // Assign each neutral-boson-capable EW current index of this permutation a
  // compact auxiliary-photon slot, numbered 0, 1, ... in scan order. Slots
  // only need to be unique within one permutation, since the internal currents
  // (including the aux region) are reset before every permutation.
  //
  // A current is capable if it spans a contiguous run of charged leptons in
  // which every generation is separately balanced: a neutral boson only arises
  // from particle-antiparticle fusion of (dressed) fermion currents, and by
  // induction any range hosting one is generation-balanced. This is a
  // position-based superset of the actual PHOTON_AND_Z currents, and covers
  // crossed pairings in same-flavour states (e.g. eeee), which do fuse.
  const int n_ptcl {_perm_size};
  const int n_real {(n_ptcl * (n_ptcl - 1)) / 2};

  // index(k, l, n) of the internal current spanning positions k..l (cf.
  // recursion.h); here l = k + m.
  auto current_index = [n_ptcl](int k, int m) {
    return n_ptcl * m + k - (m + 1) * m / 2;
  };

  row.assign(n_real, -1);
  int n_slots {0};
  for (int m {1}; m < n_ptcl; ++m) {
    for (int k {0}; k < n_ptcl - m - 1; ++k) {
      // Internal positions k..k+m map to permutation entries (k+1)..(k+m+1).
      bool all_leptons {true};
      std::map<int, int> generation_balance;
      for (int pos {k}; pos <= k + m; ++pos) {
        const int gen {
            lepton_generations[permutations[perm_idx * n_ptcl + pos + 1]]};
        if (gen == 0) {
          all_leptons = false;
          break;
        }
        generation_balance[std::abs(gen)] += (gen > 0) ? 1 : -1;
      }
      if (!all_leptons)
        continue;
      bool balanced {true};
      for (const auto& [generation, balance] : generation_balance)
        if (balance != 0)
          balanced = false;
      if (balanced)
        row[current_index(k, m)] = n_slots++;
    }
  }
  return n_slots;
}

void Permutations::append_full_permutations_for_melia_permuation(
    const Flavour_process& proc, const std::vector<int>& melia_perm, int qcd_sign)
{
  // External photons are not supported yet.
  assert(proc.n_photons() == 0);

  // Treat trivial zero-lepton case.
  if (proc.n_lepton_pairs() == 0) {
    for (size_t i {0}; i < melia_perm.size(); ++i) {
      permutations.push_back(melia_perm[i]);
    }
    signs.push_back(qcd_sign);
    n_perm++;
    qed_permutation_counts.push_back(1);
    return;
  }

  // Multi-pair (di-boson) case, e.g. e+ e- mu+ mu-. Handled separately below so
  // that the well-tested single-pair path stays unchanged.
  if (proc.n_lepton_pairs() > 1) {
    append_full_permutations_for_melia_permuation_multi_pair(proc, melia_perm,
                                                             qcd_sign);
    return;
  }

  // First determine where to insert the lepton pair.
  std::vector<size_t> insertion_points;
  int quark_counter {0};
  for (size_t i {2}; i < melia_perm.size(); ++i) {
    if (proc[melia_perm[i]] == GLUON) {
      if (quark_counter % 2 == 0) {
        insertion_points.push_back(i);
      }
    }
    else {
      if (quark_counter % 2 == 0) {
        insertion_points.push_back(i);
      }
      quark_counter++;
    }
  }
  insertion_points.push_back(melia_perm.size());

  // Now, for each insertion, append the full permutation.
  for (auto j : insertion_points) {
    for (size_t i {0}; i < melia_perm.size(); ++i) {
      permutations.push_back(melia_perm[i]);
      if (j == i + 1) {
        // Find and append lepton.
        int idx;
        for (idx = 0; idx < proc.n_ptcl(); ++idx) {
          const Ptcl_num p {proc.particle_all_outgoing(idx)};
          if (is_lepton(p) && !is_antiparticle(p))
            break;
        }
        permutations.push_back(idx);
        // Find and append positron.
        for (idx = 0; idx < proc.n_ptcl(); ++idx) {
          const Ptcl_num p {proc.particle_all_outgoing(idx)};
          if (is_lepton(p) && is_antiparticle(p))
            break;
        }
        permutations.push_back(idx);
      }
    }
    signs.push_back(qcd_sign);
  }

  n_perm += insertion_points.size();
  qed_permutation_counts.push_back(insertion_points.size());
}

namespace {

// Sign of a permutation given as the images perm[0..n-1] of 0..n-1
int permutation_parity(const std::vector<int>& perm)
{
  std::vector<char> seen(perm.size(), 0);
  int transpositions {0};
  for (size_t i {0}; i < perm.size(); ++i) {
    if (seen[i])
      continue;
    size_t j {i};
    int len {0};
    while (!seen[j]) {
      seen[j] = 1;
      j = static_cast<size_t>(perm[j]);
      ++len;
    }
    transpositions += len - 1;
  }
  return (transpositions % 2 == 0) ? 1 : -1;
}

// Valid positions at which a (colour-singlet) lepton pair may be inserted into
// a colour-ordered list. A pair may be placed at a QCD boundary (running quark
// counter even), and either before or after an already-inserted lepton-pair
// block, but never *inside* such a block (its two leptons must stay adjacent so
// they can form a single neutral-boson current). Returns positions in [2, size].
std::vector<size_t>
lepton_insertion_points(const Flavour_process& proc, const std::vector<int>& list)
{
  std::vector<size_t> points;
  int quark_counter {0};
  size_t i {2};
  while (i < list.size()) {
    const Ptcl_num p {proc[list[i]]};
    if (is_lepton(p)) {
      // Start of an adjacent (l, lbar) block; allow insertion before it, then
      // skip the whole block. Leptons do not change the quark parity.
      if (quark_counter % 2 == 0)
        points.push_back(i);
      i += 2;
      continue;
    }
    if (p == GLUON) {
      if (quark_counter % 2 == 0)
        points.push_back(i);
    }
    else {
      if (quark_counter % 2 == 0)
        points.push_back(i);
      quark_counter++;
    }
    ++i;
  }
  points.push_back(list.size());
  return points;
}

} // namespace

void Permutations::append_full_permutations_for_melia_permuation_multi_pair(
    const Flavour_process& proc, const std::vector<int>& melia_perm, int qcd_sign)
{
  // Group the charged leptons by generation (|flavour|) into particles and
  // antiparticles (all-outgoing convention).
  std::map<int, std::vector<int>> parts, antis;
  for (int idx {0}; idx < proc.n_ptcl(); ++idx) {
    const Ptcl_num p {proc.particle_all_outgoing(idx)};
    if (!is_charged_lepton(p))
      continue;
    (is_antiparticle(p) ? antis : parts)[std::abs(p)].push_back(idx);
  }

  // Enumerate all distinct pairings of the leptons: for each generation there
  // are n! ways to assign its n antiparticles to its n particles. We fix the
  // particle order and permute the antiparticles, so the relative sign of a
  // pairing is the parity of that antiparticle permutation. Pairings of
  // different generations multiply. For distinct-flavour final states (e.g.
  // e+ e- mu+ mu-) every generation has a single pair, so there is exactly one
  // pairing with sign +1 and the behaviour reduces to the direct one; for
  // identical leptons (e.g. e+ e- e+ e-) this generates the exchange (crossed)
  // pairings with their antisymmetrisation sign.
  struct Pairing {
    std::vector<std::pair<int, int>> pairs;
    int sign;
  };
  std::vector<Pairing> pairings {{{}, +1}};
  for (auto& [gen, ps] : parts) {
    std::vector<int> as {antis.at(gen)};
    std::sort(as.begin(), as.end()); // reference order for the parity
    assert(ps.size() == as.size());
    std::vector<int> sigma(as.size());
    std::iota(sigma.begin(), sigma.end(), 0);
    std::vector<Pairing> next;
    do {
      const int sgn {permutation_parity(sigma)};
      for (Pairing pg : pairings) { // copy each partial pairing
        pg.sign *= sgn;
        for (size_t k {0}; k < ps.size(); ++k)
          pg.pairs.emplace_back(ps[k], as[sigma[k]]);
        next.push_back(std::move(pg));
      }
    } while (std::next_permutation(sigma.begin(), sigma.end()));
    pairings = std::move(next);
  }

  // For each pairing, insert its (l, lbar) blocks one at a time (recomputing the
  // valid boundaries on the grown list, so pairs at the same QCD boundary are
  // enumerated in all relative orders without ever splitting a block), and
  // record one sign per generated ordering: qcd_sign times the pairing sign.
  int n_orderings {0};
  for (const auto& pairing : pairings) {
    std::vector<std::vector<int>> perms {melia_perm};
    for (const auto& pr : pairing.pairs) {
      std::vector<std::vector<int>> next;
      for (const auto& base : perms) {
        for (const size_t pt : lepton_insertion_points(proc, base)) {
          std::vector<int> np;
          np.reserve(base.size() + 2);
          for (size_t i {0}; i <= base.size(); ++i) {
            if (i == pt) {
              np.push_back(pr.first);
              np.push_back(pr.second);
            }
            if (i < base.size())
              np.push_back(base[i]);
          }
          next.push_back(std::move(np));
        }
      }
      perms = std::move(next);
    }

    for (const auto& p : perms) {
      for (const int idx : p)
        permutations.push_back(idx);
      signs.push_back(qcd_sign * pairing.sign);
      ++n_orderings;
    }
  }

  n_perm += n_orderings;
  qed_permutation_counts.push_back(n_orderings);
}

std::vector<int> Permutations::mapped_qcd_permutation_for_flavour_process(
    const Flavour_process& flav_proc, int flav_channel, int qcd_perm_idx) const
{
  // copy permutation (which is valid for the base flavour channel)
  const int start {get_index_for_qcd_permutation_group(qcd_perm_idx) *
                   _perm_size};
  std::vector<int> qcdperm(_perm_size);
  std::copy_n(permutations.begin() + start, _perm_size, qcdperm.begin());

  // a stack of misplaced closing Dyck bracket indizes for each flavour
  std::map<Ptcl_num, std::stack<int>> misplaced_index_map;

  // the number of currently open Dyck brackets for each flavour
  std::map<Ptcl_num, int> n_open_brackets_map;

  for (int p {0}; p < _perm_size; ++p) {

    // retrieve unmapped flavour
    Ptcl_num ptcl {flav_proc.unmapped_ptcl(flav_channel, qcdperm[p])};

    // we only care about quarks
    if (is_quark(ptcl)) {

      // enforce all-outgoing convention
      if (qcdperm[p] < 2)
        ptcl = antiparticle(ptcl);

      if (is_antiparticle(ptcl)) {
        // anti-quarks
        if (n_open_brackets_map[-ptcl] == 0) {
          // there is no matching opening bracket for this antiquark, remember
          // this
          misplaced_index_map[-ptcl].push(p);
        }
        else {
          // there is a matching opening bracket, close it
          n_open_brackets_map[-ptcl]--;
        }
      }
      else {
        // quarks
        if (!misplaced_index_map[ptcl].empty()) {
          // there is a matching misplaced antiquark closing bracket;
          // swap the brackets to obtain the right ordering
          std::swap(qcdperm[misplaced_index_map[ptcl].top()], qcdperm[p]);

          // this bracket is now considered properly closed after the swap
          misplaced_index_map[ptcl].pop();
        }
        else {
          // there is no matching misplaced closing bracket; so remember we open
          // here
          n_open_brackets_map[ptcl]++;
        }
      }
    }
  }

  return qcdperm;
}
