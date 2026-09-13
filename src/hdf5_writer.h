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

#ifndef PEPPER_HDF5_WRITER_H
#define PEPPER_HDF5_WRITER_H

#include "pepper/config.h"

#include "event_writer.h"
#include "helicity_configurations.h"

#include "highfive/H5File.hpp"
#include "highfive/H5PropertyList.hpp"

#include <string>
#include <unordered_map>

class Hdf5_writer : public Event_writer {

public:
  Hdf5_writer(const std::string& filename, const Settings&, Rng&);

  // Construct a writer that targets an externally-owned HighFive::File.
  // The caller retains ownership of `external_file`; it must outlive this
  // writer. Use this overload to stream LHEH5 events into an in-memory file
  // (HDF5 "core" virtual file driver) or to share a file with the caller.
  Hdf5_writer(HighFive::File& external_file, const Settings&, Rng&);

  ~Hdf5_writer() override;

  Event_output_format format() const override
  {
    return Event_output_format::hdf5;
  }

  void initialise(const Process&, const Pdf_and_alpha_s&) override;
  void finalise(const MC_result&) override;

  void write_n(const Event_handle&, int n, const MC_result&, long n_nonzero,
               long n_trials, const Process&) override;

  bool prints_zero_events() const override
  {
    return zero_weight_event_output_enabled;
  }

  // This writer wants all-zero batches for two reasons:
  // - When MPI is used, we will need to do some calls within write_n
  //   collectively across all ranks, otherwise execution would freeze.
  // - A trailing all-zero batch is accounted for by adjusting the n_trials data
  //   of a previous non-zero event, so we can actually end on an all-zero batch.
  bool wants_zero_batches() const override
  {
    return true;
  }

#if MPI_FOUND && H5_HAVE_PARALLEL
  bool wants_n_batches_based_mc_target() const override;
#endif

  bool prints_leading_colour_information() const override
  {
    return leading_colour_flow_output_enabled;
  }

  bool prints_random_number_information() const override
  {
    return random_numbers_output_enabled;
  };

private:
  void write_header(const Process&, const Pdf_and_alpha_s&);
  void set_cache_sizes(double expected_events_per_batch);
  void flush_cache();
  void write_cache();
  void clear_cache();
  void write_remaining_n_zero_events();

  bool initialised {false};

  // storage for relevant settings
  long batch_size;
  long cache_size_target;
  bool unweighting_disabled;
  bool zero_weight_event_output_enabled {false};
  bool ptcl_output_enabled;
  bool leading_colour_flow_output_enabled;
  bool random_numbers_output_enabled;
  Pepper::Helicity_treatment hel_treatment;
  std::vector<int> colours;
  std::vector<int> anticolours;
  double e_cms;
  double ew_alpha;

  // `file` is the active file used for all I/O. It points either to
  // `owned_file` (when the writer created the file itself, given a filename)
  // or to an externally-owned file passed in via the alternate constructor.
  std::unique_ptr<HighFive::File> owned_file;
  HighFive::File* file {nullptr};
  std::unordered_map<std::string, HighFive::DataSet> datasets;
  HighFive::DataTransferProps transfer_props;
  int n_ptcl_max {0};
  int n_random_numbers {0};

  // Control when the cache is flushed, either after a number of (non-zero)
  // events, or after a number of batches, such that the cache takes up about
  // `cache_size_target` bytes. At most one of the two is non-zero; if both are
  // zero, the cache is never flushed until the writer is finalised. Note that
  // collective MPI writes require the use of the batch-based cache logic,
  // because only a batch count is guaranteed to stay in step across ranks.
  size_t event_cache_size {0};
  size_t batch_cache_size {0};

  // Upper limit on the number of events that a single chunk of the data sets
  // may span: the number of events all ranks together write per flush of the
  // cache, capped by the number of events the file is expected to hold in
  // total, so that we do not lay out the file in chunks larger than the file
  // itself. Zero if neither of the two is known ahead of time, which leaves
  // the chunk size uncapped.
  size_t max_events_per_chunk {0};

  size_t n_written_across_all_ranks {0};
  size_t n_cached_batches {0};
  size_t n_zero_events {0};
  std::vector<std::array<double, 12>> evt_cache;
  std::vector<std::array<double, 13>> ptcl_cache;
  std::vector<std::vector<double>> random_numbers_cache;
  std::vector<std::vector<double>> weights_cache;

  mutable double write_events_duration {0.0};
};

#endif
