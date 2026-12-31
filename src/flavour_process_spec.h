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

#include <set>

class Flavour_process_spec {
  public:
    Flavour_process_spec(const std::string&);
    void rotate_w_to_z_exchange();
    const std::vector<Ptcl_num>& particles() const { return _particles; }
    Ptcl_num operator[](int i) const { return _particles[i]; }
    Ptcl_num particle_all_outgoing(int i) const;
    std::string particle_name(int i) const
    {
      return string_from_particle(_particles[i]);
    }
    int n() const { return _n; }
    int n_qcd() const;
    int n_gluons() const;
    int n_photons() const;
    int n_quark_pairs() const;
    int n_lepton_pairs() const;
    int n_lepton_antilepton_pairs() const;
    int n_lepton_neutrino_pairs() const;
    std::map<Ptcl_num, int> quark_pair_counts() const;
    std::string qcd_only_uid() const;
    std::string normalized_qcd_only_uid() const;
    std::vector<std::string> equivalent_qcd_only_uids() const;
    std::string uid() const;

    friend std::ostream& operator<<(std::ostream& o,
                                    const Flavour_process_spec& p)
    {
      return o << p.uid();
    }

  private:
    void calculate_particle_type_numbers() const;
    std::set<Ptcl_num> quark_flavors() const;
    std::string
    relabeled_qcd_only_uid(const std::map<Ptcl_num, Ptcl_num>&) const;
    std::vector<Ptcl_num> _particles;
    int _n {0};
    mutable int _n_qcd {-1};
    mutable int _n_gluons {-1};
    mutable int _n_photons {-1};
    mutable int _n_quark_pairs {-1};
    mutable int _n_lepton_antilepton_pairs {-1};
    mutable int _n_lepton_neutrino_pairs {-1};
};

#endif
