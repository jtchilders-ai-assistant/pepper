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

void Flavour_process_spec::calculate_particle_type_numbers() const
{
  _n_gluons = 0;
  _n_photons = 0;
  _n_quark_pairs = 0;
  _n_lepton_pairs = 0;
  for (int i {0}; i < _n; ++i) {
    const Ptcl_num ptcl {i < 2 ? antiparticle(_particles[i]) : _particles[i]};
    if (ptcl == GLUON) {
      _n_gluons++;
    }
    else if (ptcl == PHOTON) {
      _n_photons++;
    }
    else if (ptcl > 0) {
      if (is_quark(ptcl)) {
        _n_quark_pairs++;
      }
      else if (is_lepton(ptcl)) {
        _n_lepton_pairs++;
      }
    }
  }
}
