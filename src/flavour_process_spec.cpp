// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "flavour_process_spec.h"

#include <cassert>
#include <set>

Flavour_process_spec::Flavour_process_spec(const std::string& string_spec) :
  _particles {process_spec_to_particles(string_spec)},
  _n {static_cast<int>(_particles.size())}
{
}

void Flavour_process_spec::rotate_w_to_z_exchange()
{
  if (n_lepton_neutrino_pairs() == 0)
    return;

  // Determine particle counts, with particle-antiparticle pairs "annihilated"
  std::map<Ptcl_num, int> particle_counts;
  for (int i {0}; i < _n; ++i) {
    const Ptcl_num p {particle_all_outgoing(i)};
    if (is_fermion(p)) {
      if (p > 0)
        particle_counts[p]++;
      else
        particle_counts[-p]--;
    }
  }

  // SU(2)-rotate remaining antiparticles being part of flavor-diagonal pairs
  for (int i {0}; i < _n; ++i) {
    const int p {particle_all_outgoing(i)};
    if (p < 0 && particle_counts[-p] < 0) {
      _particles[i] = su2_partner(_particles[i]);
      particle_counts[-p]++;
    }
  }

  // Update particle type numbers
  _n_lepton_neutrino_pairs--;
  _n_lepton_antilepton_pairs++;
}

Ptcl_num Flavour_process_spec::particle_all_outgoing(int i) const
{
  if (i < 2)
    return antiparticle(_particles[i]);
  return _particles[i];
}

int Flavour_process_spec::n_qcd() const
{
  if (_n_qcd == -1)
    calculate_particle_type_numbers();
  return _n_qcd;
}

int Flavour_process_spec::n_gluons() const
{
  if (_n_gluons == -1)
    calculate_particle_type_numbers();
  return _n_gluons;
}

int Flavour_process_spec::n_photons() const
{
  if (_n_photons == -1)
    calculate_particle_type_numbers();
  return _n_photons;
}

int Flavour_process_spec::n_quark_pairs() const
{
  if (_n_quark_pairs == -1)
    calculate_particle_type_numbers();
  return _n_quark_pairs;
}

int Flavour_process_spec::n_lepton_pairs() const
{
  if (_n_lepton_antilepton_pairs == -1 || _n_lepton_neutrino_pairs == -1)
    calculate_particle_type_numbers();
  return _n_lepton_antilepton_pairs + _n_lepton_neutrino_pairs;
}

int Flavour_process_spec::n_lepton_antilepton_pairs() const
{
  if (_n_lepton_antilepton_pairs == -1)
    calculate_particle_type_numbers();
  return _n_lepton_antilepton_pairs;
}

int Flavour_process_spec::n_lepton_neutrino_pairs() const
{
  if (_n_lepton_neutrino_pairs == -1)
    calculate_particle_type_numbers();
  return _n_lepton_neutrino_pairs;
}

std::map<Ptcl_num, int> Flavour_process_spec::quark_pair_counts() const
{
  std::map<int, int> counts;
  for (int i {0}; i < _n; ++i) {
    const int ptcl {particle_all_outgoing(i)};
    if (is_quark(ptcl) && !is_antiparticle(ptcl)) {
      counts[ptcl]++;
    }
  }
  return counts;
} // LCOV_EXCL_LINE

void Flavour_process_spec::calculate_particle_type_numbers() const
{
  _n_gluons = 0;
  _n_photons = 0;
  int n_quarks = 0;
  int n_charged_leptons = 0;
  int n_neutrinos = 0;

  for (int i {0}; i < _n; ++i) {
    const Ptcl_num ptcl {i < 2 ? antiparticle(_particles[i]) : _particles[i]};
    if (ptcl == GLUON) {
      _n_gluons++;
      continue;
    }
    if (ptcl == PHOTON) {
      _n_photons++;
      continue;
    }
    if (is_quark(ptcl)) {
      n_quarks++;
      continue;
    }
    if (is_charged_lepton(ptcl)) {
      n_charged_leptons++;
      continue;
    }
    if (is_neutrino(ptcl)) {
      n_neutrinos++;
      continue;
    }
  }

  assert(n_quarks % 2 == 0);
  _n_quark_pairs = n_quarks / 2;
  _n_qcd = _n_gluons + (2 * _n_quark_pairs);

  assert((n_charged_leptons - n_neutrinos) % 2 == 0);
  _n_lepton_antilepton_pairs = 0;
  _n_lepton_neutrino_pairs = 0;
  // Pure charged-lepton (e.g. e+ e- mu+ mu-) or pure neutrino final states form
  // opposite-sign / neutrino-antineutrino pairs coupling to a neutral gauge
  // boson; a single mixed charged-lepton + neutrino forms a W (lepton-neutrino)
  // pair. NOTE: the general multi-pair case beyond a single pair is currently
  // only wired up for the hardcoded di-boson (ZZ -> e+ e- mu+ mu-) channel.
  if (n_neutrinos == 0)
    _n_lepton_antilepton_pairs = n_charged_leptons / 2;
  else if (n_charged_leptons == 0)
    _n_lepton_antilepton_pairs = n_neutrinos / 2;
  else if (n_neutrinos == 1 && n_charged_leptons == 1)
    _n_lepton_neutrino_pairs = 1;
}

std::string Flavour_process_spec::qcd_only_uid() const
{
  std::string id = "2_" + std::to_string(n_qcd() - 2);
  for (int i {0}; i < _n; ++i) {
    if (is_colour_charged(_particles[i]))
      id += "__" + particle_name(i);
  }
  return id;
} // LCOV_EXCL_LINE

// The color structure is invariant under a relabeling of quark flavors, as
// long as (a) the pattern of equal and distinct flavors and (b) the relative
// PDG ordering of the distinct flavors are preserved. The latter is required
// because the Melia basis construction iterates quark pairs in PDG order,
// cf. Melia_dyck_words::fill_base_to_proc_perm(). QCD is flavor-blind, so the
// up/down type does not need to be preserved.

std::set<Ptcl_num> Flavour_process_spec::quark_flavors() const
{
  std::set<Ptcl_num> flavors;
  for (int i {0}; i < _n; ++i) {
    if (is_quark(_particles[i]))
      flavors.insert(std::abs(_particles[i]));
  }
  return flavors;
} // LCOV_EXCL_LINE

std::string Flavour_process_spec::relabeled_qcd_only_uid(
    const std::map<Ptcl_num, Ptcl_num>& flavor_map) const
{
  std::string id = "2_" + std::to_string(n_qcd() - 2);
  for (int i {0}; i < _n; ++i) {
    const Ptcl_num p {_particles[i]};
    if (!is_colour_charged(p))
      continue;
    Ptcl_num relabeled {p};
    if (is_quark(p)) {
      const Ptcl_num flavor {flavor_map.at(std::abs(p))};
      relabeled = p < 0 ? -flavor : flavor;
    }
    id += "__" + string_from_particle(relabeled);
  }
  return id;
} // LCOV_EXCL_LINE

std::string Flavour_process_spec::normalized_qcd_only_uid() const
{
  // Map the k-th smallest flavor to the k-th canonical flavor (d, u, s, c, b,
  // t), such that e.g. "c cb -> b bb" and "d db -> u ub" share a single color
  // factor file.
  std::map<Ptcl_num, Ptcl_num> flavor_map;
  Ptcl_num next {DOWN_QUARK};
  for (const Ptcl_num f : quark_flavors())
    flavor_map[f] = next++;
  return relabeled_qcd_only_uid(flavor_map);
} // LCOV_EXCL_LINE

std::vector<std::string> Flavour_process_spec::equivalent_qcd_only_uids() const
{
  // Enumerate every order-preserving relabeling of the quark flavors, i.e.
  // map the k distinct flavors onto each k-element subset of the canonical
  // flavors (d, u, s, c, b, t), preserving their relative order. All resulting
  // process IDs share the same color structure. Subsets are enumerated as bit
  // masks in increasing order, hence the first entry uses the k smallest
  // canonical flavors and thus coincides with normalized_qcd_only_uid().
  const std::set<Ptcl_num> flavors {quark_flavors()};
  const auto k = static_cast<int>(flavors.size());
  constexpr int n_canonical_flavors {TOP_QUARK - DOWN_QUARK + 1};
  std::vector<std::string> uids;
  for (unsigned mask {0}; mask < (1U << n_canonical_flavors); ++mask) {
    int n_bits {0};
    for (int b {0}; b < n_canonical_flavors; ++b)
      n_bits += static_cast<int>((mask >> b) & 1U);
    if (n_bits != k)
      continue;
    std::map<Ptcl_num, Ptcl_num> flavor_map;
    auto flavor = flavors.begin();
    for (int b {0}; b < n_canonical_flavors; ++b) {
      if (((mask >> b) & 1U) != 0U)
        flavor_map[*flavor++] = DOWN_QUARK + b;
    }
    uids.push_back(relabeled_qcd_only_uid(flavor_map));
  }
  assert(!uids.empty());
  return uids;
} // LCOV_EXCL_LINE

std::string Flavour_process_spec::uid() const
{
  std::string id = "2_" + std::to_string(_n - 2);
  for (int i {0}; i < _n; ++i) {
    id += "__" + particle_name(i);
  }
  return id;
} // LCOV_EXCL_LINE
