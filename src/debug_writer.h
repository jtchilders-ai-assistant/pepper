/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_DEBUG_WRITER_H
#define PEPPER_DEBUG_WRITER_H

#include "event_writer.h"
#include "helicity_configurations.h"

#include <fstream>

struct Settings;

using Pepper::Helicity_treatment;

class Debug_writer : public Event_writer {

public:
  Debug_writer(const std::string& filepath, const Settings&, Rng&);

  Event_output_format format() const override
  {
    return Event_output_format::debug;
  }

  void initialise(const Process&, const Pdf_and_alpha_s&) override;

  void write_n(const Event_handle&, int n, const MC_result&, long n_nonzero,
               long n_trials, const Process&) override;

  bool prints_zero_events() const override
  {
    return zero_weight_event_output_enabled;
  }

  // This writer prints data that is not kept by an Event_store, e.g. currents.
  bool supports_shuffled_events() const override { return false; }

  bool prints_leading_colour_information() const override
  {
    return leading_colour_flow_output_enabled;
  }


private:
  long n_nonzero_written {0};
  std::ofstream out;
  bool zero_weight_event_output_enabled {false};
  bool leading_colour_flow_output_enabled;
  std::vector<int> colours;
  std::vector<int> anticolours;
};

#endif
