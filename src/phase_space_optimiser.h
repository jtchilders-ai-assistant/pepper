/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson <isaacson@fnal.gov>
 * SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PHASE_SPACE_OPTIMISER_H
#define PHASE_SPACE_OPTIMISER_H

class Event_handle;
struct Phase_space_settings;

#include <memory>
#include <string>

namespace Pepper {

class Phase_space_optimiser {
public:
  Phase_space_optimiser() = default;
  virtual ~Phase_space_optimiser() = default;
  Phase_space_optimiser(const Phase_space_optimiser&) = delete;
  Phase_space_optimiser& operator=(const Phase_space_optimiser&) = delete;
  Phase_space_optimiser(Phase_space_optimiser&&) noexcept = default;
  Phase_space_optimiser& operator=(Phase_space_optimiser&&) noexcept = default;

  // Optimisation
  virtual void add_training_data(Event_handle&) = 0;
  virtual void optimise() = 0;

  // Map and apply Jacobian of the mapping to the weights
  virtual void map_random_numbers(Event_handle&) = 0;
  virtual void fill_weights(Event_handle&) const = 0;

  // Read/write the (optimised) mapping
  virtual void write(const std::string& path_stem) = 0;
  virtual void read(const std::string& path_stem) = 0;
};

class Dummy_optimiser : public Phase_space_optimiser {
public:
  void add_training_data(Event_handle&) override {}
  void optimise() override {}

  void map_random_numbers(Event_handle&) override {}
  void fill_weights(Event_handle&) const override {}

  void write(const std::string&) override {}
  void read(const std::string&) override {}
};

std::unique_ptr<Phase_space_optimiser>
create_phase_space_optimiser(const Phase_space_settings&, int n_dim);

} // end of namespace Pepper

#endif
