// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Christian Gütschow <chris.g@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "hdf5_phase_space_reader.h"
#include "event_handle.h"
#include "mpi.h"
#include "flavour_process.h"
#include "paths.h"
#include "print.h"
#include "settings.h"
#include "timing.h"
#include "utilities.h"

#include "pepper/lheh5/labels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace Paths;
using namespace HighFive;

namespace {

// Column index of `key` within the given LHEH5 data set layout.
size_t column_index(const std::vector<std::string>& keys,
                    const std::string& key)
{
  const auto it {std::find(keys.cbegin(), keys.cend(), key)};
  if (it == keys.cend())
    throw std::runtime_error {"There is no LHEH5 column named \"" + key +
                              "\", hence phase-space points can not be read"
                              " back in."};
  return static_cast<size_t>(std::distance(keys.cbegin(), it));
}

// Column names of an LHEH5 data set. They are stored in an attribute called
// "properties" since the LHEH5 format version 2.1.0, while earlier versions
// named some of these attributes after their data sets instead.
std::vector<std::string> column_names(const HighFive::DataSet& dataset)
{
  const std::vector<std::string> attributes {dataset.listAttributeNames()};
  if (attributes.empty())
    throw std::runtime_error {"The LHEH5 data set \"" + dataset.getPath() +
                              "\" does not name its columns, hence"
                              " phase-space points can not be read back in."};
  const bool has_properties {std::find(attributes.cbegin(), attributes.cend(),
                                       "properties") != attributes.cend()};
  std::vector<std::string> names;
  dataset.getAttribute(has_properties ? "properties" : attributes.front())
      .read(names);
  return names;
}

// Number of columns of a two-dimensional data set.
size_t n_columns(const HighFive::DataSet& dataset)
{
  return dataset.getSpace().getDimensions().back();
}

} // namespace

Hdf5_phase_space_reader::Hdf5_phase_space_reader(const Flavour_process& proc,
                                                 const Settings& s)
    : Phase_space_generator {s.e_cms}
{
  // for now, our implementation assumes that only a single partonic channel
  // exists

  // the input filename is given by the "generator" setting
  const std::string& filename {s.phase_space.generator};

  Timer timer;
#if MPI_FOUND && H5_HAVE_PARALLEL
  INFO("Phase-space points will be read collectively from \"", filename, "\"");
  HighFive::FileAccessProps props;
  props.add(MPIOFileAccess {MPI_COMM_WORLD, MPI_INFO_NULL});
  props.add(MPIOCollectiveMetadata {});
  file = std::make_unique<File>(filename, File::ReadOnly, props);
  transfer_props.add(UseCollectiveIO {});
#else
  INFO("Phase-space points will be read from \"", filename, "\"");
  file = std::make_unique<File>(path_with_rank_info(filename), File::ReadOnly);
#endif
  timer.register_elapsed({Timing::Task::Hdf5_phase_space_points_open});

  // resolve the column layout of the input file, which can not be assumed to
  // be Pepper's, since the LHEH5 format version 2.7.0 allows for further
  // weight columns in any order
  HighFive::DataSet events_data {file->getDataSet("events")};
  HighFive::DataSet particles_data(file->getDataSet("particles"));
  const std::vector<std::string> ekeys {column_names(events_data)};
  event_start_column = column_index(ekeys, "start");
  event_ps_w_column = column_index(ekeys, "EXTRA__PSWeight");
  const size_t event_trials_column {column_index(ekeys, "trials")};
  const std::vector<std::string> pkeys {column_names(particles_data)};
  particle_px_column = column_index(pkeys, "px");
  particle_py_column = column_index(pkeys, "py");
  particle_pz_column = column_index(pkeys, "pz");
  particle_e_column = column_index(pkeys, "e");

  check_phase_space_weight_definition(filename);
  read_n_phase_space_random_numbers(filename, s);
  read_phase_space_generator_description(filename);

  // determine event range for this rank
  const size_t n_events_all_ranks {
      file->getDataSet("events").getSpace().getDimensions().front()};
  const int n_ranks {Mpi::n_ranks()};
  const int rank {Mpi::rank()};
  const size_t first_event {rank * n_events_all_ranks / n_ranks};
  size_t last_event {((rank + 1) * n_events_all_ranks / n_ranks) - 1};
  if (rank == n_ranks - 1)
    last_event = n_events_all_ranks - 1;
  const size_t n_events {last_event - first_event + 1};

  // In the following, read all events (later we might only read a chunk every
  // now and then, and move the logic
  // to fill_p_and_do_first_ps_w_update accordingly).

  // read all events
  std::vector<size_t> eoffsets {first_event, 0};
  std::vector<size_t> ecounts {n_events, n_columns(events_data)};
  events_data.select(eoffsets, ecounts).read(events, transfer_props);
  n_events_available = n_events;

  // Each stored event accounts for exactly one trial if and only if the run
  // that produced the file kept all of its phase-space points. Otherwise (i.e.
  // when zero-weight events were filtered out, or when events were rejected
  // during unweighting) the points we read do not line up with the trials of
  // that run anymore, and its sampling decisions can not be reproduced.
  double n_trials {0.0};
  for (const std::vector<double>& event : events)
    n_trials += event[event_trials_column];
  if (n_trials > static_cast<double>(n_events)) {
    WARN("The phase-space point input file \"", filename, "\" accounts for ",
         n_trials, " trials, but stores only ", n_events,
         " points, i.e. some of its points have been discarded. The remaining"
         " points are still re-evaluated, but the sampling decisions of the"
         " run that produced them can not be reproduced. Write the input file"
         " with `[events] zero_weight_output_disabled = false' and without"
         " unweighting if you need to reproduce that run exactly.");
  }

  // read all particle information
  std::vector<size_t> poffsets {(size_t)events.front()[event_start_column], 0};
  size_t nps(proc.n_ptcl());
  std::vector<size_t> pcounts {n_events * nps, n_columns(particles_data)};
  particles_data.select(poffsets, pcounts).read(particles, transfer_props);
}

void Hdf5_phase_space_reader::read_n_phase_space_random_numbers(
    const std::string& filename, const Settings& s)
{
  HighFive::DataSet proc_data_set {file->getDataSet("procInfo")};
  const std::vector<std::string> keys {column_names(proc_data_set)};
  std::vector<std::vector<double>> proc_data;
  proc_data_set.read<std::vector<std::vector<double>>>(proc_data,
                                                       transfer_props);

  const bool has_n_random_numbers_column {
      std::find(keys.cbegin(), keys.cend(), "numRandomNumbers") !=
      keys.cend()};
  if (proc_data.empty() || !has_n_random_numbers_column) {
    WARN("The \"procInfo\" data set of the phase-space point input file \"",
         filename, "\" does not provide the \"numRandomNumbers\" column,"
         " which was written optionally before the LHEH5 format version"
         " 2.4.0. Without it, the number of random numbers the original run"
         " consumed per phase-space point is unknown, its random-number"
         " sequence can not be followed, and the run can not be reproduced.");
    return;
  }

  // Since the LHEH5 format version 2.7.0, a negative count signals that the
  // number is not provided, which is the case e.g. for files written by Sherpa.
  const int n_random_numbers {static_cast<int>(
      proc_data.front()[column_index(keys, "numRandomNumbers")])};
  if (n_random_numbers < 0) {
    WARN("The \"procInfo\" data set of the phase-space point input file \"",
         filename, "\" does not provide the number of random numbers the"
         " original run consumed per phase-space point. Hence its"
         " random-number sequence can not be followed, and the run can not be"
         " reproduced.");
    return;
  }

  // The stored count comprises the random numbers consumed by the phase-space
  // generator plus, if the original run sampled helicities, the one used for
  // the helicity selection. We assume that the present run treats helicities
  // the same way, which it has to anyway to reproduce the original run.
  n_phase_space_random_numbers = n_random_numbers;
  if (s.helicity_settings.treatment == Pepper::Helicity_treatment::sampled)
    n_phase_space_random_numbers--;

  if (n_phase_space_random_numbers < 0) {
    throw std::runtime_error {
        "The \"procInfo\" data set of the phase-space point input file \"" +
        filename + "\" reports fewer random numbers per event than the"
        " helicity sampling of this run alone consumes."};
  }
}

void Hdf5_phase_space_reader::check_phase_space_weight_definition(
    const std::string& filename)
{
  // How the nominal weight is split into the "EXTRA__MEWeight" and
  // "EXTRA__PSWeight" components is generator-specific since the LHEH5 format
  // version 2.7.0. Only Pepper defines the latter as the phase-space Jacobian
  // that is needed here. Files that do not name their generator, because they
  // predate the version 2.5.0, are assumed to stem from Pepper, since no other
  // generator wrote that column back then.
  std::array<int, 3> version {};
  file->getDataSet("version").read<std::array<int, 3>>(version, transfer_props);
  if (version < LHEH5::first_version_with_generator_attributes)
    return;
  const HighFive::DataSet init_data_set {file->getDataSet("init")};
  std::string name;
  if (init_data_set.hasAttribute("generatorName"))
    init_data_set.getAttribute("generatorName").read(name);
  if (name.empty() || case_insensitive_equal(name, PROJECT_NAME))
    return;
  throw std::runtime_error {
      "The phase-space point input file \"" + filename +
      "\" has been written by \"" + name + "\", whose \"EXTRA__PSWeight\""
      " column is not a phase-space Jacobian as written by " PROJECT_NAME
      ", hence its phase-space points can not be re-used."};
}

void Hdf5_phase_space_reader::read_phase_space_generator_description(
    const std::string& filename)
{
  // The generator attributes are only written since the LHEH5 format version
  // 2.5.0, hence consult the version before asking for them.
  std::array<int, 3> version {};
  file->getDataSet("version").read<std::array<int, 3>>(version, transfer_props);
  std::string name;
  if (version >= LHEH5::first_version_with_generator_attributes) {
    const HighFive::DataSet init_data_set {file->getDataSet("init")};
    if (init_data_set.hasAttribute("phasespaceGenerator"))
      init_data_set.getAttribute("phasespaceGenerator").read(name);
  }

  // Even a file that is new enough can leave the phase-space generator
  // unspecified, e.g. when `pepper-h5edit` copies events out of a file that
  // predates 2.5.0: it stamps the output with the current format version, but
  // has no generator name to pass on. Treat that like a file that predates the
  // attributes altogether, so that the conservative Chili outlier filter is
  // not silently lost along the chain.
  if (name.empty() || case_insensitive_equal(name, unknown_ps_name)) {
    ps_name = unknown_ps_name;
    INFO("The phase-space point input file \"", filename,
         "\" (LHEH5 format version ", version[0], ".", version[1], ".",
         version[2],
         ") does not identify the phase-space generator that produced its"
         " points. It is therefore reported as \"", ps_name,
         "\", and the Chili outlier filter is applied in case they stem from"
         " Chili. For points from any other generator, this changes nothing,"
         " because the filter only zeroes the weight of points whose"
         " kinematics Chili could not resolve.");
    ps_requires_chili_outlier_filter = true;
    return;
  }

  ps_name = name;
  // Match a substring rather than the full name, such that the filter is also
  // applied for Chili variants beyond the "Basic Chili" we have right now.
  ps_requires_chili_outlier_filter = case_insensitive_contains(ps_name, "Chili");
  INFO("The phase-space points have been produced by the phase-space generator"
       " \"", ps_name, "\".");
}

void Hdf5_phase_space_reader::fill_p_and_do_first_ps_w_update(
    Event_handle& evt) const
{
  const int batch_size {evt.h.batch_size};
  if (n_events_read + batch_size > static_cast<int>(n_events_available)) {
    throw std::runtime_error {
        "The phase-space point input file provides only " +
        std::to_string(n_events_available) +
        " points, which is not enough for the requested number of events."};
  }
  for (int i {0}; i < batch_size; ++i) {
    const int eidx {i + n_events_read};
    evt.h.ps_w(i) *= events[eidx][event_ps_w_column];
    for (int p {0}; p < evt.h.n_ptcl; ++p) {
      const int pidx {static_cast<int>(events[eidx][event_start_column] -
                                       events[0][event_start_column] + p)};
      // Incoming particles are stored with flipped signs in the output, cf.
      // Hdf5_writer::write_n(), so undo that here.
      const double prefac {(p < 2) ? -1.0 : 1.0};
      evt.h.px(i, p) = prefac * particles[pidx][particle_px_column];
      evt.h.py(i, p) = prefac * particles[pidx][particle_py_column];
      evt.h.pz(i, p) = prefac * particles[pidx][particle_pz_column];
      evt.h.e(i, p) = prefac * particles[pidx][particle_e_column];
    }
    // The longitudinal momentum fractions are not part of the output, but they
    // are needed to evaluate the PDFs. Recover them from the energies of the
    // incoming particles, which is how the phase-space generators define them
    // in the first place. Note that this is insensitive to any z-direction
    // shuffling that has been applied before the points were written out.
    evt.h.x1(i) = std::abs(evt.h.e(i, 0)) / (e_cms / 2.0);
    evt.h.x2(i) = std::abs(evt.h.e(i, 1)) / (e_cms / 2.0);
  }
  n_events_read += batch_size;
}
