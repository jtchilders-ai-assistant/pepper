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

#ifndef PEPPER_FLAVOUR_PROCESS_H
#define PEPPER_FLAVOUR_PROCESS_H

#include "flavour_process_spec.h"
#include "monte_carlo.h"
#include "sm.h"

#include <map>
#include <string>
#include <vector>

struct Helicity_settings;
struct Settings;

class Flavour_process {

public:
  Flavour_process(const Flavour_process_spec&);
  void add_flavour_channel(const Flavour_process_spec&);
  Ptcl_num operator[](int i) const { return particles[i]; }
  Ptcl_num particle_all_outgoing(int i) const
  {
    return main_spec.particle_all_outgoing(i);
  }
  int n_ptcl() const { return main_spec.n(); }
  int n_qcd() const { return main_spec.n_qcd(); }
  int n_gluons() const { return main_spec.n_gluons(); }
  int n_photons() const { return main_spec.n_photons(); }
  int n_quark_pairs() const { return main_spec.n_quark_pairs(); }
  int n_lepton_pairs() const { return main_spec.n_lepton_pairs(); }
  int n_lepton_antilepton_pairs() const
  {
    return main_spec.n_lepton_antilepton_pairs();
  }
  int n_lepton_neutrino_pairs() const
  {
    return main_spec.n_lepton_neutrino_pairs();
  }
  std::map<Ptcl_num, int> quark_pair_counts() const
  {
    return main_spec.quark_pair_counts();
  }
  std::string qcd_only_uid() const { return main_spec.qcd_only_uid(); }
  std::string normalized_qcd_only_uid() const
  {
    return main_spec.normalized_qcd_only_uid();
  }
  std::vector<std::string> equivalent_qcd_only_uids() const
  {
    return main_spec.equivalent_qcd_only_uids();
  }
  std::string uid() const { return main_spec.uid(); }
  std::string particle_name(int i) const
  {
    return string_from_particle(particles[i]);
  }
  double averaging_factor(const Helicity_settings&) const;
  double coupling_factor(double g_s, double g_em) const;
  double initial_state_symmetry_factor() const;
  double final_state_symmetry_factor() const;
  int n_channels() const { return _n_channels; };
  Ptcl_num unmapped_ptcl(int channel, int p) const
  {
    return particles[(channel * main_spec.n()) + p];
  }
  // true if all quarks of the channel are conjugated with respect to the base
  bool is_charge_conjugated(int channel) const;

  friend std::ostream& operator<<(std::ostream& o, const Flavour_process& p)
  {
    return o << p.main_spec.uid();
  }

  std::string spec() const
  {
    return particles_to_process_spec_n(particles, main_spec.n());
  }

  void add_helicity_training_data(int i, double weight)
  {
    per_helicity_results[i].sum += weight;
    per_helicity_results[i].sum2 += weight * weight;
    per_helicity_results[i].n_trials += 1;
    if (weight != 0.0) {
      per_helicity_results[i].n_nonzero_after_cuts += 1;
      per_helicity_results[i].n_nonzero += 1;
    }
  }

  std::vector<MC_result>& helicity_mc_results() { return per_helicity_results; }
  double helicity_selection_weight(int i) const
  {
    return _hel_selection_weights[i];
  }
  double& helicity_selection_weight(int i)
  {
    return _hel_selection_weights[i];
  }
  void init_default_selection_weights();
  void init_default_selection_weights(int);
  void set_selection_weights_from_variances();

private:
  bool is_relabelling_or_conjugation_of_base(int channel) const;

  /// The main process specification used as the representative
  /// of all flavor channels.
  Flavour_process_spec main_spec;

  /// Particles of all flavor channels (including the main channel).
  /// The vector contains (_n_channels x n) elements,
  /// and each successive series of n elements denotes the particles
  /// of one mapped process.
  std::vector<Ptcl_num> particles;

  /// The number of flavor channels
  int _n_channels {0};

  std::vector<MC_result> per_helicity_results;
  std::vector<double> _hel_selection_weights;
};

#endif
