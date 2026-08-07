/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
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

  void fill_p_and_do_first_ps_w_update(Event_handle&) const override;
  void do_second_ps_w_update(Event_handle&) const override {}

  bool is_host_only() const override { return true; }
  bool allows_optimisation() const override { return false; }

  // The momenta have already been symmetrised when they were written out.
  bool provides_symmetrised_momenta() const override { return true; }

  // for now, the implementation assumes that there is a single file for a
  // single flavour process
  bool allows_multiple_flavour_processes() const override { return false; }

private:
  std::unique_ptr<HighFive::File> file;
  HighFive::DataTransferProps transfer_props;
  std::vector<std::vector<double> > events, particles, pinfo;

  // column indices within the "events" and "particles" data sets
  size_t event_start_column {0};
  size_t event_ps_w_column {0};
  size_t particle_px_column {0};
  size_t particle_py_column {0};
  size_t particle_pz_column {0};
  size_t particle_e_column {0};

  size_t n_events_available {0};
  mutable int n_events_read {0};
};

#endif
