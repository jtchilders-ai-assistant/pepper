/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson <isaacson@fnal.gov>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_T_CHANNEL_INTEGRATOR
#define PEPPER_T_CHANNEL_INTEGRATOR

#include "pepper/config.h"

#include "Kokkos_Core.hpp"

#include "phase_space.h"
#include "settings.h"
#include "paths.h"
#include "phase_space_manipulator.h"
#include "phase_space_optimiser.h"

#include <filesystem>

class Event_handle;
class Flavour_process;
class Phase_space_manipulator;

namespace detail {
  struct Cuts_data;
}

namespace fs = std::filesystem;

class T_channel : public Phase_space_generator {
public:
  T_channel(const Flavour_process&, const Settings&);
  ~T_channel() override {};

  void fill_momenta_and_weights(Event_handle&) const override;
  void update_weights(Event_handle&) const override;

  int n_random_numbers() const override { return 3 * (n_ptcl - 2) - 4 + 2; }

  void add_training_data(Event_handle&) override;
  void optimise() override;
  void stop_optimisation() override;
  void bias_phase_space(Event_handle&) override;

  bool is_host_only() const override { return false; }
  bool requires_chili_outlier_filter() const override { return true; }
  bool allows_phase_space_biasing() const override { return true; }

  void write_to_cache(const std::string& procname) override
  {
    fs::path out_path {Paths::process_cache + "/t_channel/"};
    fs::create_directories({out_path});
    optimiser->write(out_path.string() + procname);
  }

  void read_from_cache(const std::string& procname) override
  {
    fs::path out_path {Paths::process_cache + "/t_channel/"};
    fs::create_directories({out_path});
    optimiser->read(out_path.string() + procname);
  }

private:
  int n_ptcl;
  int type;
  mutable std::unique_ptr<Pepper::Phase_space_optimiser> optimiser;
  bool should_bias_phase_space {false};
  Kokkos::View<detail::Cuts_data> d_data;
  Kokkos::View<detail::Cuts_data,Kokkos::HostSpace> h_data;
  Kokkos::View<double*> d_etmin;
  std::unique_ptr<Phase_space_manipulator> biaser;
  std::vector<double> etmin;
  Kokkos::View<double*> d_ms;
  std::vector<double> ms;
};

#endif
