/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2025 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef EVENT_READER_H
#define EVENT_READER_H

#include "pepper/config.h"
#include "helicity_configurations.h"

#include <string>

#if HDF5_FOUND
#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <highfive/H5File.hpp>
#include <highfive/H5PropertyList.hpp>
PEPPER_SUPPRESS_WARNINGS_POP
#endif

class Event_handle;
class Process;

struct MC_targets;

class Event_reader {
public:
  Event_reader(const std::string& path = "");

  void initialise();
  void validate(const MC_targets& mc_targets, const Event_handle&, const Process&,
                Pepper::Helicity_treatment) const;

  const std::string& path() const { return _path; }
  bool has_input() const { return !_path.empty(); }
  bool has_random_numbers() const { return _has_random_numbers; }
  bool has_phase_space_weights() const { return _has_phase_space_weights; }

  // try to read data and update event data; return false if the attempt fails
  bool read_random_numbers_if_available(Event_handle&) const;
  bool read_phase_space_weights_if_available(Event_handle&) const;

  size_t offset() const { return _offset; }
  void set_offset(size_t i) { _offset = i; }

  long n_events_remaining() const
  {
#if HDF5_FOUND
    return static_cast<long>(phase_space_weights.size() - _offset);
#else
    return 0;
#endif
  }

private:
  std::string _path;
  bool _has_random_numbers {false};
  bool _has_phase_space_weights {false};
  size_t _offset {0};
#if HDF5_FOUND
  void validate_mc_targets(const MC_targets&, int batch_size) const;
  void validate_n_phase_space_random_numbers(int) const;
  void validate_proc(const Process&) const;
  std::vector<std::vector<double>> random_numbers, phase_space_weights;
  int n_random_numbers_per_event {0};
  int n_ptcl {0};
  std::vector<int> version {{2, 0, 0}};
#endif
};

#endif
