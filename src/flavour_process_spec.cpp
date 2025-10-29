// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "flavour_process_spec.h"

Flavour_process_spec::Flavour_process_spec(const std::string& string_spec) :
  _particles {process_spec_to_particles(string_spec)},
  _n {static_cast<int>(_particles.size())}
{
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
  if (_n_lepton_pairs == -1)
    calculate_particle_type_numbers();
  return _n_lepton_pairs;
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
  int n_leptons = 0;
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
    // Note that a particle can be a lepton and a neutrino,
    // therefore there are no `continue` statements below.
    if (is_lepton(ptcl)) {
      n_leptons++;
    }
    if (is_neutrino(ptcl)) {
      n_neutrinos++;
    }
  }

  // TODO: It is misleading to sort into lepton+neutrino pairs and "pure"
  // neutrino pairs, given that a neutrino is also a lepton. Just use three
  // variables, that are properly named, for the individual pair types and the
  // sum.

  _n_lepton_neutrino_pairs = n_neutrinos;

  assert(n_quarks % 2 == 0);
  _n_quark_pairs = n_quarks / 2;

  assert((n_leptons - 2 * n_neutrinos) % 2 == 0);
  _n_lepton_pairs = (n_leptons - 2 * n_neutrinos) / 2;

  _n_qcd = _n_gluons + (2 * _n_quark_pairs);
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

std::string Flavour_process_spec::uid() const
{
  std::string id = "2_" + std::to_string(_n - 2);
  for (int i {0}; i < _n; ++i) {
    id += "__" + particle_name(i);
  }
  return id;
} // LCOV_EXCL_LINE
