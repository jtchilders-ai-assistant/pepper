/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_FLAVOUR_PROCESS_SPEC_H
#define PEPPER_FLAVOUR_PROCESS_SPEC_H

#include "sm.h"

class Flavour_process_spec {
  public:
    Flavour_process_spec(const std::string&);
    const std::vector<Ptcl_num>& particles() const { return _particles; }
    int n() const { return _n; }
    int n_gluons() const;
    int n_photons() const;
    int n_quark_pairs() const;
    int n_lepton_pairs() const;
    int n_lepton_neutrino_pairs() const;
  private:
    void calculate_particle_type_numbers() const;
    std::vector<Ptcl_num> _particles;
    int _n {0};
    mutable int _n_gluons {-1};
    mutable int _n_photons {-1};
    mutable int _n_quark_pairs {-1};
    mutable int _n_lepton_pairs {-1};
    mutable int _n_lepton_neutrino_pairs {-1};
};

#endif
