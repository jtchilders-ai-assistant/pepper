// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_reader.h"

#include "event_handle.h"
#include "monte_carlo.h"
#include "mpi.h"
#include "print.h"
#include "process.h"

#include "pepper/lheh5/labels.h"

#include <stdexcept>
#include <string>

#if HDF5_FOUND
#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <highfive/H5File.hpp>
#include <highfive/H5PropertyList.hpp>
PEPPER_SUPPRESS_WARNINGS_POP
using namespace HighFive;
#if !MPI_FOUND || !H5_HAVE_PARALLEL
#include "paths.h" // for Paths::path_with_rank_info
#endif
#endif

using Pepper::Helicity_treatment;

// Small helper function for formatting the warning
// about a mismatch with the event input format version.
std::string to_version_string(const std::array<int, 3>& version_components)
{
  std::string result;
  for (int component : version_components)
    result += "." + std::to_string(component);
  return result.substr(1);
}

Event_reader::Event_reader(const std::string& path) : _path {path}
{
  if (_path.empty())
    return;
#if !HDF5_FOUND
  throw std::invalid_argument {
      "Can not read from `" + _path +
      "' because HDF5 has not been found at configuration."};
#endif
}

#if HDF5_FOUND
struct Event_range { size_t begin, n; };
// TODO: this logic is also used by the Hdf5_phase_space_reader, de-duplicate
Event_range range_for_dataset(const HighFive::DataSet& dataset)
{
  // determine event range for this rank
  const size_t n_events_all_ranks {
      dataset.getSpace().getDimensions().front()};
  const int n_ranks {Mpi::n_ranks()};
  const int rank {Mpi::rank()};
  const size_t first_event {rank * n_events_all_ranks / n_ranks};
  size_t last_event {((rank + 1) * n_events_all_ranks / n_ranks) - 1};
  if (rank == n_ranks - 1)
    last_event = n_events_all_ranks - 1;
  const size_t n_events {last_event - first_event + 1};
  return {first_event, n_events};
}
#endif

void Event_reader::initialise()
{
  if (_path.empty())
    return;
#if HDF5_FOUND
  // init random number file
  std::unique_ptr<HighFive::File> file;
  HighFive::DataTransferProps transfer_props;
#if MPI_FOUND && H5_HAVE_PARALLEL
  INFO("Phase-space random numbers will be read collectively from \"",
       _path, "\"");
  HighFive::FileAccessProps props;
  props.add(MPIOFileAccess {MPI_COMM_WORLD, MPI_INFO_NULL});
  props.add(MPIOCollectiveMetadata {});
  file = std::make_unique<File>(_path, File::ReadOnly, props);
  transfer_props.add(UseCollectiveIO {});
#else
  INFO("Phase-space random numbers will be read from \"", _path,
       "\"");
  file = std::make_unique<File>(Paths::path_with_rank_info(_path),
                                File::ReadOnly);
#endif

  // In the following, read all events (later we might only read a chunk every
  // now and then, and move the logic
  // to fill_p_and_do_first_ps_w_update accordingly).

  HighFive::DataSet version_dataset {file->getDataSet("version")};
  std::array<int, 3> version_data {};
  version_dataset.read<std::array<int, 3>>(version_data, transfer_props);
  if (version_data != LHEH5::format_version) {
    WARN("The current event input format version (",
         to_version_string(LHEH5::format_version),
         ") does not match the version specified in the \"version\" dataset "
         "in the event input file \"",
         _path, "\" (", to_version_string(version_data), ").");
  }

  HighFive::DataSet proc_dataset {file->getDataSet("procInfo")};
  std::vector<std::vector<double>> proc_data;
  proc_dataset.read<std::vector<std::vector<double>>>(proc_data,
                                                      transfer_props);
  n_ptcl = static_cast<int>(proc_data[0][1]);
  // The "numRandomNumbers" column is optional in files written before the
  // LHEH5 format version 2.4.0, so do not blindly index into the row.
  const size_t n_random_numbers_column {
      LHEH5::hdf5_process_keys(true).size() - 1};
  if (proc_data[0].size() > n_random_numbers_column) {
    n_random_numbers_per_event =
        static_cast<int>(proc_data[0][n_random_numbers_column]);
  }

  if (file->exist("randomNumbers")) {
    // Since the LHEH5 format version 2.7.0, a negative count signals that the
    // number of random numbers is not provided, which must not be the case if
    // they are written out.
    if (n_random_numbers_per_event < 0) {
      throw std::runtime_error {
          "The event input file \"" + _path + "\" has random numbers, but"
          " its \"procInfo\" data set does not provide their number."};
    }
    HighFive::DataSet r_data {file->getDataSet("randomNumbers")};
    Event_range r_range {range_for_dataset(r_data)};
    std::vector<size_t> eoffsets {r_range.begin, 0};
    std::vector<size_t> ecounts {
        r_range.n, static_cast<size_t>(n_random_numbers_per_event)};
    r_data.select(eoffsets, ecounts).read(random_numbers, transfer_props);
    _has_random_numbers = true;
    // validate
    for (const auto& row : random_numbers) {
      if (!std::all_of(row.cbegin(), row.cend(),
                       [](double r) { return r >= 0.0 && r < 1.0; })) {
        ERROR("All input random numbers r must satisfy 0 <= r < 1.0."
              " Please make sure that only floating-point random numbers"
              " satisfying this condition are present"
              " in the randomNumber data set of your event input file \"",
              _path, "\".");
        std::exit(1);
      }
    }
  }

  if (file->exist("weights")) {
    HighFive::DataSet w_data {file->getDataSet("weights")};
    Event_range w_range {range_for_dataset(w_data)};
    std::vector<size_t> w_offsets {w_range.begin, 0};
    std::vector<size_t> w_counts {w_range.n, 1};
    w_data.select(w_offsets, w_counts).read(phase_space_weights, transfer_props);
    _has_phase_space_weights = true;
  }

#endif
}

void Event_reader::validate(const MC_targets& mc_targets, const Event_handle& evt,
                            const Process& proc,
                            Helicity_treatment hel_treatment) const
{
#if HDF5_FOUND
  if (_path.empty())
    return;
#if HELICITY_BLOCK_SIZE > 1
  if (_has_random_numbers && hel_treatment == Helicity_treatment::sampled &&
      evt.h.batch_size > 1) {
    ERROR("Random number input is enabled, but helicity sampling is enabled"
          " and the event batch size (= ", evt.h.batch_size, ") > 1."
          " Since blocks of up to ", HELICITY_BLOCK_SIZE, " events share"
          " the same helicity configuration, this is currently not supported."
          " Please set the event batch size to 1,"
          " or contact the authors for additional information.");
    std::exit(1);
  }
#endif
  validate_mc_targets(mc_targets, evt.h.batch_size);
  validate_n_phase_space_random_numbers(evt.h.n_phase_space_random_numbers);
  validate_proc(proc);
#else
  (void)mc_targets;
  (void)evt;
  (void)proc;
  (void)hel_treatment;
#endif
}

#if HDF5_FOUND
void Event_reader::validate_mc_targets(const MC_targets& mc_targets,
                                       int batch_size) const
{
  size_t n_events {static_cast<size_t>(mc_targets.n_min_batches) * batch_size};
  if (!random_numbers.empty() &&
      n_events != random_numbers.size()) {
    ERROR("The total number of events requested (", n_events,
          ") does not match the number of rows in the \"randomNumbers\" dataset"
          " in the event input file \"",
          _path, "\" (", random_numbers.size(), ").");
    std::exit(1);
  }
  if (!phase_space_weights.empty() &&
      n_events != phase_space_weights.size()) {
    ERROR("The total number of events requested (", n_events,
          ") does not match the number of rows in the \"weights\" dataset"
          " in the event input file \"",
          _path, "\" (", phase_space_weights.size(), ").");
    std::exit(1);
  }

  // For some MC target criteria, we can not guarantee to meet them a priori,
  // so let's print a warning.
  if (!std::isinf(mc_targets.max_rel_stddev) || mc_targets.n_min_nonzero > 0) {
    WARN("There is no guarantee that all of the defined Monte-Carlo targets",
         " (", mc_targets, ") can be met given the ", n_events,
         " in the event input file \"", _path, "\".");
  }
}

void Event_reader::validate_n_phase_space_random_numbers(int n) const
{
  if (random_numbers.empty())
    return;
  if (random_numbers[0].size() != static_cast<size_t>(n) + 1) {
    ERROR("The number of random numbers needed to generate"
          " one phase-space point including the helicity configuration (",
          n + 1,
          ") does not match the number of columns in the \"randomNumbers\""
          " dataset in the event input file \"",
          _path, "\" (", random_numbers[0].size(), ").");
    std::exit(1);
  }
}

void Event_reader::validate_proc(const Process& proc) const
{
  if (proc.n_procs() != 1) {
    ERROR("Event input files can currently only be used for"
          " single flavor processes, but the number of flavor processes"
          " is ", proc.n_procs(), ".");
    std::exit(1);
  }
  if (proc.n_ptcl() != n_ptcl) {
    ERROR(
        "The number of particles of the process (", proc.n_ptcl(),
        ") does not match the number of particles specified in the \"procInfo\""
        " dataset in the event input file \"",
        _path, "\" (", n_ptcl, ").");
    std::exit(1);
  }
}
#endif

bool Event_reader::read_random_numbers_if_available(Event_handle& evt) const
{
#if HDF5_FOUND
  if (!_has_random_numbers)
    return false;
  evt.pull_random_numbers_from_device();
  // if we want to use the momentum rans from a file overwrite them afterwards
  const int batch_size {evt.h.batch_size};
  for (int i {0}; i < batch_size; ++i) {
    const auto eidx {_offset + i};
    for (int ii {0}; ii < n_random_numbers_per_event - 1; ++ii)
      evt.h.r(i, ii) = random_numbers[eidx][ii];
    if (evt.h.helicity_treatment == Helicity_treatment::sampled) {
      const int block {i / HELICITY_BLOCK_SIZE};
      evt.h.r_hel(block) =
          random_numbers[eidx][n_random_numbers_per_event - 1];
    }
  }
  evt.push_random_numbers_to_device();
  return true;
#else
  (void)evt;
#endif
  return false;
}

bool Event_reader::read_phase_space_weights_if_available(Event_handle& evt) const
{
#if HDF5_FOUND
  if (!_has_phase_space_weights)
    return false;
  const int batch_size {evt.h.batch_size};
  for (int i {0}; i < batch_size; ++i) {
    const auto eidx {_offset + i};
    evt.h.ps_w(i) = phase_space_weights[eidx][0];
  }
  evt.push_phase_space_weights_to_device();
  return true;
#else
  (void)evt;
#endif
  return false;
}
