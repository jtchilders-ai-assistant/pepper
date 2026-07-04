/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PHASE_SPACE_MANIPULATOR_H
#define PHASE_SPACE_MANIPULATOR_H

#include <memory>
#include <string>

class Event_handle;

class Phase_space_manipulator {
public:
  virtual ~Phase_space_manipulator() = default;

  virtual void fill_biasing_factor(Event_handle&) const = 0;
};

std::unique_ptr<Phase_space_manipulator>
create_phase_space_manipulator(std::string_view spec);

class Vpt_phase_space_biaser : public Phase_space_manipulator {
public:
  void fill_biasing_factor(Event_handle&) const override;
};

class Max_ht_vpt_phase_space_biaser : public Phase_space_manipulator {
public:
  void fill_biasing_factor(Event_handle&) const override;
};

class Log_max_ht_vpt_phase_space_biaser : public Phase_space_manipulator {
public:
  void fill_biasing_factor(Event_handle&) const override;
};

class Max_ht_ttpt_phase_space_biaser : public Phase_space_manipulator {
public:
  void fill_biasing_factor(Event_handle&) const override;
};


#endif


