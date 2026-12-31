/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_T_CHANNEL_INTEGRATOR
#define PEPPER_T_CHANNEL_INTEGRATOR

#include "pepper/config.h"

#include "Kokkos_Core.hpp"

#include "phase_space.h"
#include "settings.h"
#include "phase_space_manipulator.h"
#include "phase_space_optimiser.h"

#include <filesystem>

class Event_handle;
class Flavour_process;
class Phase_space_manipulator;

namespace fs = std::filesystem;

class T_channel : public Phase_space_generator {
public:
  T_channel(const Flavour_process&, const Settings&);
  ~T_channel() override {};

  std::string name() const override { return "Basic Chili"; }

  void fill_p_and_do_first_ps_w_update(Event_handle&) const override;
  void do_second_ps_w_update(Event_handle&) const override;

  // The same-flavour di-boson (eeee) sampler needs one extra random number to
  // choose between the direct and crossed pairing channel.
  int n_random_numbers() const override
  {
    return 3 * (n_ptcl - 2) - 4 + 2 + (same_flavour_diboson ? 1 : 0);
  }

  // True iff this is a same-flavour four-lepton di-boson process (e+ e- e+ e-),
  // which uses the multi-channel eeee sampler. Static so it can be evaluated in
  // the member initialiser list (before the optimiser, which sizes itself from
  // n_random_numbers()).
  static bool detect_same_flavour_diboson(const Flavour_process&);

  void add_training_data(Event_handle&) override;
  void optimise() override;
  void bias_phase_space(Event_handle&) override;

  bool is_host_only() const override { return false; }
  bool requires_chili_outlier_filter() const override { return true; }
  bool allows_phase_space_biasing() const override { return true; }

  void write_to_cache(const std::string& process_cache,
                      const std::string& procname) override
  {
    fs::path out_path {process_cache + "/t_channel/"};
    fs::create_directories({out_path});
    optimiser->write(out_path.string() + procname);
  }

  void read_from_cache(const std::string& process_cache,
                       const std::string& procname) override
  {
    fs::path out_path {process_cache + "/t_channel/"};
    fs::create_directories({out_path});
    optimiser->read(out_path.string() + procname);
  }

private:
  int n_ptcl;
  Ptcl_num resonance;
  // Second resonance for the hardcoded di-boson channel; NO_PTCL otherwise
  Ptcl_num resonance2 {NO_PTCL};
  // Same-flavour di-boson (e+ e- e+ e-): use the multi-channel eeee sampler that
  // also enhances the crossed lepton pairing. False for distinct-flavour
  // (e+ e- mu+ mu-), which uses the single-channel eemumu sampler.
  bool same_flavour_diboson {false};
  mutable std::unique_ptr<Pepper::Phase_space_optimiser> optimiser;
  bool should_bias_phase_space {false};
  Kokkos::View<Cuts_settings> d_data;
  Kokkos::View<Cuts_settings, Kokkos::HostSpace> h_data;
  Kokkos::View<double*> d_etmin;
  std::unique_ptr<Phase_space_manipulator> biaser;
  std::vector<double> etmin;
  Kokkos::View<double*> d_ms;
  std::vector<double> ms;
};

#endif
