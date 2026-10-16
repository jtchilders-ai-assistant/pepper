/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2026 Christian Gütschow <chris.g@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef HDF5_PHASE_SPACE_READER_H
#define HDF5_PHASE_SPACE_READER_H

#include "pepper/config.h"

#include "phase_space.h"
#include "highfive/H5File.hpp"
#include "highfive/H5PropertyList.hpp"

class Flavour_process;
struct Settings;

class Hdf5_phase_space_reader : public Phase_space_generator {
public:
  Hdf5_phase_space_reader(const Flavour_process&, const Settings&);
  ~Hdf5_phase_space_reader() override {}

  std::string name() const override { return ps_name; }

  void fill_p_and_do_first_ps_w_update(Event_handle&) const override;
  void do_second_ps_w_update(Event_handle&) const override {}

  // We do not consume any random numbers ourselves, but we report the
  // phase-space dimensionality of the run that produced the input file, such
  // that the random numbers which are not used for the phase space are drawn
  // at the same positions of the random-number sequence as they were in that
  // run, and the run can be reproduced.
  int n_random_numbers() const override
  {
    return n_phase_space_random_numbers;
  }

  // Chili can not always resolve the kinematics of a point, in which case the
  // point is given a zero weight. Such points are part of what we read
  // whenever the input file kept its zero-weight events, so the same filter
  // has to run here as it did in the run that produced them. Input files that
  // do not identify their phase-space generator are assumed to stem from
  // Chili; for points from any other generator the filter is a no-op anyway.
  bool requires_chili_outlier_filter() const override
  {
    return ps_requires_chili_outlier_filter;
  }

  bool is_host_only() const override { return true; }
  bool allows_optimisation() const override { return false; }

  // The momenta have already been symmetrised when they were written out.
  bool provides_symmetrised_momenta() const override { return true; }

  // for now, the implementation assumes that there is a single file for a
  // single flavour process
  bool allows_multiple_flavour_processes() const override { return false; }

private:
  // Fill n_phase_space_random_numbers from the "procInfo" data set.
  void read_n_phase_space_random_numbers(const std::string&, const Settings&);

  // Fill ps_name from the attributes of the "init" data set.
  void read_phase_space_generator_description(const std::string&);

  // Throw unless the "EXTRA__PSWeight" column is a phase-space Jacobian.
  void check_phase_space_weight_definition(const std::string&);

  std::unique_ptr<HighFive::File> file;
  HighFive::DataTransferProps transfer_props;
  std::vector<std::vector<double> > events, particles;

  // Reported in place of the phase-space generator name when the input file
  // does not identify it. Files can also carry this verbatim, because it is
  // propagated to the output like any other name.
  static constexpr const char* unknown_ps_name {"Unknown"};

  // Name of the phase-space generator that produced the points we read,
  // taken over from the input file such that they are propagated to any
  // output written by this run. The fallback value is kept when the input
  // file does not identify its phase-space generator.
  std::string ps_name {unknown_ps_name};

  // whether ps_name identifies a Chili phase-space generator, cf.
  // requires_chili_outlier_filter()
  bool ps_requires_chili_outlier_filter {false};

  // column indices within the "events" and "particles" data sets
  size_t event_start_column {0};
  size_t event_ps_w_column {0};
  size_t particle_px_column {0};
  size_t particle_py_column {0};
  size_t particle_pz_column {0};
  size_t particle_e_column {0};

  // number of random numbers the original run consumed per event to sample its
  // phase-space point, cf. n_random_numbers()
  int n_phase_space_random_numbers {0};

  size_t n_events_available {0};
  mutable int n_events_read {0};
};

#endif
