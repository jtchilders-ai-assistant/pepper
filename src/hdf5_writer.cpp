// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Joshua Isaacson
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "hdf5_writer.h"

#include "citations.h"
#include "event_cache_size.h"
#include "event_handle.h"
#include "fill_leading_colour_information.h"
#include "monte_carlo.h"
#include "mpi.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "process.h"
#include "settings.h"
#include "sm.h"
#include "timing.h"

#include "pepper/lheh5/labels.h"

#include <array>

// Sherpa might expect us to use a single process, which we emulate by labelling
// all processes with the same index ("1"), and adding a single proc to the
// "procInfo" data, with the summed cross section of all procs
#define SHERPA_READIN_COMPAT_MODE 1

using Pepper::Helicity_treatment;

using namespace Paths;
using namespace HighFive;

Hdf5_writer::Hdf5_writer(const std::string& filename, const Settings& s,
                         Rng& _rng)
    : Event_writer {_rng},
      batch_size {s.batch_size},
      cache_size_target {s.event_cache_size},
      unweighting_disabled {s.unweighting_disabled},
      zero_weight_event_output_enabled {s.zero_weight_event_output_enabled},
      ptcl_output_enabled {s.particles_output_enabled},
      leading_colour_flow_output_enabled {s.leading_colour_flow_output_enabled},
      random_numbers_output_enabled {s.random_numbers_output_enabled},
      hel_treatment {s.helicity_settings.treatment},
      e_cms {s.e_cms},
      ew_alpha {sm_properties::getInstance().halpha_em()}
{
  Timer timer;
#if MPI_FOUND && H5_HAVE_PARALLEL
  INFO("Events will be written collectively in LHEH5 format to \"", filename, "\"");
  HighFive::FileAccessProps props;
  props.add(MPIOFileAccess {MPI_COMM_WORLD, MPI_INFO_NULL});
  props.add(MPIOCollectiveMetadata {});
  owned_file = std::make_unique<File>(filename, File::Overwrite, props);
  transfer_props.add(UseCollectiveIO {});
#else
  INFO("Events will be written in LHEH5 format to \"", filename, "\"");
  owned_file =
      std::make_unique<File>(path_with_rank_info(filename), File::Overwrite);
#endif
  file = owned_file.get();
  timer.register_elapsed({Timing::Task::Hdf5_open});
}

Hdf5_writer::Hdf5_writer(HighFive::File& external_file, const Settings& s,
                         Rng& _rng)
    : Event_writer {_rng},
      batch_size {s.batch_size},
      cache_size_target {s.event_cache_size},
      unweighting_disabled {s.unweighting_disabled},
      zero_weight_event_output_enabled {s.zero_weight_event_output_enabled},
      ptcl_output_enabled {s.particles_output_enabled},
      leading_colour_flow_output_enabled {s.leading_colour_flow_output_enabled},
      random_numbers_output_enabled {s.random_numbers_output_enabled},
      hel_treatment {s.helicity_settings.treatment},
      e_cms {s.e_cms},
      ew_alpha {sm_properties::getInstance().halpha_em()},
      file {&external_file}
{
  // Caller owns the file (e.g. an in-memory HDF5 core-driver file used as a
  // ring buffer), so no transfer_props for collective MPI I/O are added here.
}

void Hdf5_writer::initialise(const Process& proc,
                             const Pdf_and_alpha_s& pdf_and_alphas)
{
  Timer timer;
  Citations::register_citation("HDF5-based LHE storage (LHEH5) v2",
                               "Hoeche:2019rti,Bothmann:2023ozs");

  if (ptcl_output_enabled) {
    colours.resize(proc.n_ptcl());
    anticolours.resize(proc.n_ptcl());
  }
  // The per-event stride of the "particles" data set. This is needed to size
  // the caches below, hence it is determined here and not in write_header(),
  // which only writes it out.
  n_ptcl_max = proc.n_ptcl();
  // Note that this is recorded in the procInfo data set even when the random
  // numbers themselves are not written out, such that a run reading back the
  // phase-space points of this file can reproduce its random-number sequence.
  n_random_numbers = proc.ps_generator().n_random_numbers();
  // if available, add one random number for the helicity selection
  if (hel_treatment == Helicity_treatment::sampled)
    n_random_numbers++;
  // How many events of a batch end up in the cache: all of them when
  // zero-weight events are written out too, and otherwise only those that
  // survive the cuts and, if it is enabled, the unweighting -- which is what
  // the process' expected efficiency accounts for.
  const double expected_events_per_batch {
      zero_weight_event_output_enabled
          ? static_cast<double>(batch_size)
          : proc.expected_efficiency() * static_cast<double>(batch_size)};
  set_cache_sizes(expected_events_per_batch);
  write_header(proc, pdf_and_alphas);
  initialised = true;
  timer.register_elapsed({Timing::Task::Hdf5_init});
}

void Hdf5_writer::finalise(const MC_result& result)
{
  // write generated cross section result
  const auto result_data =
      std::array<double, 2> {result.mean(), result.stddev()};
  auto result_data_set = file->createDataSet<double>(
      "generatedResult", DataSpace::From(result_data));
  result_data_set.write(result_data, transfer_props);
  result_data_set.createAttribute("properties", LHEH5::cross_section_keys());

  // write run statistics
  const auto stats_data = std::array<long, 3> {
      result.n_trials, result.n_nonzero_after_cuts, result.n_nonzero};
  auto stats_data_set =
      file->createDataSet<long>("runStatistics", DataSpace::From(stats_data));
  stats_data_set.write(stats_data, transfer_props);
  stats_data_set.createAttribute("properties", LHEH5::stats_keys());
}

void Hdf5_writer::set_cache_sizes(double expected_events_per_batch)
{
  const Event_cache_layout layout {
      std::tuple_size_v<decltype(evt_cache)::value_type>,
      std::tuple_size_v<decltype(ptcl_cache)::value_type>,
      n_ptcl_max,
      n_random_numbers,
      ptcl_output_enabled,
      random_numbers_output_enabled};
  const size_t bytes_per_event {cached_bytes_per_event(layout)};
  const auto target_bytes =
      static_cast<size_t>(std::max(cache_size_target, 0L));

  // Flushing the cache after a fixed number of events bounds its size, whereas
  // flushing it after a fixed number of batches can only target a size, since
  // the number of events per batch is only known on average. We can only make
  // use of the former when writes do not have to be collective across ranks.
  // Without parallel HDF5, every rank writes its own file, so they never are.
#if MPI_FOUND && H5_HAVE_PARALLEL
  const bool writes_are_collective {Mpi::n_ranks() > 1};
#else
  constexpr bool writes_are_collective {false};
#endif

  // How many ranks contribute events to the file this writer is filling.
  const auto n_ranks_per_file =
      static_cast<double>(writes_are_collective ? Mpi::n_ranks() : 1);

  double events_per_flush {0.0};
  if (writes_are_collective) {
    batch_cache_size = cache_size_in_batches(target_bytes, bytes_per_event,
                                             expected_events_per_batch);
    event_cache_size = 0;
    events_per_flush =
        static_cast<double>(batch_cache_size) * expected_events_per_batch;
  }
  else {
    event_cache_size = cache_size_in_events(target_bytes, bytes_per_event);
    batch_cache_size = 0;
    events_per_flush = static_cast<double>(event_cache_size);
  }

  // Reserve the cache up front: growing it geometrically once it is nearly
  // full would transiently take up much more memory than the user asked for.
  // Batch-based flushing only targets the cache size, so leave some headroom
  // for batches that turn out to be more efficient than expected.
  const double reserve_headroom {writes_are_collective ? 1.2 : 1.0};
  const auto n_reserved =
      static_cast<size_t>(events_per_flush * reserve_headroom);
  evt_cache.reserve(n_reserved);
  if (ptcl_output_enabled)
    ptcl_cache.reserve(n_reserved * static_cast<size_t>(n_ptcl_max));
  if (random_numbers_output_enabled) {
    random_numbers_cache.reserve(n_reserved);
    weights_cache.reserve(n_reserved);
  }

  // Chunks may not span more events than are written in one go, nor more than
  // the file is expected to hold in the end; either of the two limits can be
  // unknown, in which case it does not constrain the chunk size.
  max_events_per_chunk =
      static_cast<size_t>(events_per_flush * n_ranks_per_file);
  const double expected_n_events {static_cast<double>(expected_n_batches()) *
                                  expected_events_per_batch * n_ranks_per_file};
  if (expected_n_events >= 1.0) {
    const auto n_events = static_cast<size_t>(expected_n_events);
    max_events_per_chunk = (max_events_per_chunk == 0)
                               ? n_events
                               : std::min(max_events_per_chunk, n_events);
  }

  if (target_bytes == 0) {
    INFO("Events will be cached in memory until the output file is finalised");
  }
  else if (writes_are_collective) {
    INFO("Events will be cached in chunks of ", batch_cache_size,
         " batches, i.e. of about ",
         format_memory_size(static_cast<size_t>(events_per_flush) *
                            bytes_per_event),
         " per rank on average");
  }
  else {
    INFO("Events will be cached in chunks of ", event_cache_size,
         " events, i.e. of at most ",
         format_memory_size(event_cache_size * bytes_per_event));
  }
}

Hdf5_writer::~Hdf5_writer()
{
  Timer timer;
  // Account for n_trials which have not been attached to any event yet.
  write_cache();
  write_remaining_n_zero_events();
  write_events_duration += timer.elapsed();

  using namespace Timing;

  register_duration({Task::Event_generation, Task::Output, Task::Hdf5_write},
                    write_events_duration);

  // Explicitly delete the HDF5 file, such that we can measure the duration of
  // this operation. This can be significant, depending on the number of events
  // in RAM and the filesystem. (Only applicable when we own the file; if it
  // was provided externally, closing is the caller's responsibility.)
  if (owned_file) {
    timer.reset();
    owned_file.reset();
    file = nullptr;
    timer.register_elapsed({Task::Hdf5_close});
  }
}

#if MPI_FOUND && H5_HAVE_PARALLEL
bool Hdf5_writer::wants_n_batches_based_mc_target() const
{
  // If there is more than one MPI rank, using some other Monte Carlo target
  // (such as the integration error),
  // which would lead to a different number of batches on each rank,
  // would break our collective MPI synchronisation.
  return (Mpi::n_ranks() > 1);
}
#endif

void Hdf5_writer::write_header(const Process& proc,
                               const Pdf_and_alpha_s& pdf_and_alphas)
{
  const int n_procs {proc.n_procs()};

  // determine beam particles via a heuristic approach
  std::array<int, 2> beams {-1, -1};
  if (pdf_and_alphas.pdf_enabled()) {
    // PDF use is enabled, for now we assume that this means that we are doing
    // proton-proton collisions
    beams[0] = 2212;
    beams[1] = 2212;
  }
  else if (n_procs == 1) {
    // no PDF is used, but there is only a single process, so let's use its
    // initial-state particles as pure partonic beams in this case
    beams[0] = proc[0][0];
    beams[1] = proc[0][1];
  }

  // obtain PDF info
  const int lhapdf_id {pdf_and_alphas.lhapdf_id()};

  const auto& version_data = LHEH5::format_version;
  auto version_data_set = file->createDataSet<int>("version", DataSpace::From(version_data));
  version_data_set.write(version_data, transfer_props);

  // write init data
  const std::vector<double> init_data {static_cast<double>(beams[0]),
                                       static_cast<double>(beams[1]),
                                       e_cms / 2.0,
                                       e_cms / 2.0,
                                       0,
                                       0,
                                       static_cast<double>(lhapdf_id),
                                       static_cast<double>(lhapdf_id),
                                       // as in the Les Houches Accord, 4
                                       // flags weighted events whose maximum
                                       // weight is not provided, and the
                                       // negative sign that weights can be
                                       // negative, which can never be ruled
                                       // out, e.g. for PDFs with negative
                                       // values
                                       unweighting_disabled ? -4.0 : -3.0,
                                       static_cast<double>(n_procs)};
  auto init_data_set =
      file->createDataSet<double>("init", DataSpace::From(init_data));
  init_data_set.write(init_data, transfer_props);
  init_data_set.createAttribute("properties", LHEH5::hdf5_file_keys());

  // add additional generator attributes to init data
  init_data_set.createAttribute("generatorName", std::string {PROJECT_NAME});
  init_data_set.createAttribute("generatorVersion",
                                std::string {PROJECT_VERSION});
  init_data_set.createAttribute("phasespaceGenerator",
                                proc.ps_generator().name());
  init_data_set.createAttribute("description", std::string {""});

  // write process data
  const std::vector<std::string>& proc_data_keys = LHEH5::hdf5_process_keys(true);
#if SHERPA_READIN_COMPAT_MODE
  std::vector<std::vector<double>> proc_data(
      1, std::vector<double>(proc_data_keys.size(), 0.0));
  proc_data[0][0] = 1;
  // npLO counts all particles, incoming and outgoing. Consumers derive the
  // per-event stride M of the "particles" data set as max(npLO, npNLO + 1)
  // over all procInfo rows.
  proc_data[0][1] = proc.n_ptcl();
  // We do not support NLO processes yet.
  proc_data[0][2] = -1;
  Value_with_error xs;
  if (proc.has_partial_results()) {
    for (int i {0}; i < n_procs; i++) {
      const MC_result& partial_result {proc.survey_data.partial_results[i]};
      xs.value += partial_result.mean();
      xs.error += square(partial_result.stddev());
    }
    xs.error = std::sqrt(xs.error);
  }
  else {
    WARN("Per-process cross section was set to NaN in the HDF5 output, "
         "because the data is not available, "
         "possibly due to a skipped optimization.");
    xs.value = xs.error = NAN;
  }
  proc_data[0][3] = xs.value;
  proc_data[0][4] = xs.error;
  if (unweighting_disabled) {
    proc_data[0][5] = 1.0;
  }
  else {
    if (proc.has_partial_max_weights()) {
      double w_max {0.0};
      for (int i {0}; i < n_procs; i++) {
        w_max += proc.survey_data.partial_max_weights[i];
      }
      proc_data[0][5] = w_max;
    }
    else {
      throw std::runtime_error(
          "Per-process weight maxima are not available "
          "to fill the corresponding fields in the LHEH5 procInfo data set, "
          "although unweighting is enabled.");
    }
  }
  proc_data[0][6] = n_random_numbers;
#else
  std::vector<std::vector<double>> proc_data(
      n_procs, std::vector<double>(proc_data_keys.size(), 0.0));
  for (int i {0}; i < n_procs; i++) {
    proc_data[i][0] = i + 1;
    // See the comment on npLO in the compatibility-mode branch above.
    proc_data[i][1] = proc.n_ptcl();
    // We do not support NLO processes yet.
    proc_data[i][2] = -1;
    if (proc.has_partial_results()) {
      const MC_result& partial_result {proc.survey_data.partial_results[i]};
      proc_data[i][3] = partial_result.mean();
      proc_data[i][4] = partial_result.stddev();
      proc_data[i][5] = proc.survey_data.partial_max_weights[i];
    }
    else {
      proc_data[i][3] = proc_data[i][4] = proc_data[i][5] = NAN;
    }
    proc_data[i][6] = n_random_numbers;
  }
#endif
  auto proc_info_data_set =
      file->createDataSet<double>("procInfo", DataSpace::From(proc_data));
  proc_info_data_set.write(proc_data, transfer_props);
  proc_info_data_set.createAttribute("properties", proc_data_keys);

  // Event information: the standard LHEF event keys, followed by Pepper's
  // weight columns
  const std::vector<std::string>& evt_data_keys = LHEH5::pepper_event_keys();
  DataSetCreateProps evt_props {};
  evt_props.add(
      Chunking({chunk_size_in_rows(evt_data_keys.size() * sizeof(double),
                                   max_events_per_chunk),
                evt_data_keys.size()}));
  std::vector<size_t> evt_data_dimensions_min {0, evt_data_keys.size()};
  std::vector<size_t> evt_data_dimensions_max {
      DataSpace::UNLIMITED, evt_data_keys.size()};
  auto evt_data_space {
      DataSpace(evt_data_dimensions_min, evt_data_dimensions_max)};
  file->createDataSet<double>("events", evt_data_space, evt_props)
      .createAttribute("properties", evt_data_keys);
  
  // LHEF particle information
  if (ptcl_output_enabled) {
    const std::vector<std::string>& ptcl_data_keys = LHEH5::lhef_particle_keys();
    DataSetCreateProps ptcl_props {};
    // Each event contributes n_ptcl_max rows here, so cap the chunk size at
    // the number of rows, not at the number of events, written per flush.
    ptcl_props.add(
        Chunking({chunk_size_in_rows(ptcl_data_keys.size() * sizeof(double),
                                     max_events_per_chunk *
                                         static_cast<size_t>(n_ptcl_max)),
                  ptcl_data_keys.size()}));
    std::vector<size_t> ptcl_data_dimensions_min {0, ptcl_data_keys.size()};
    std::vector<size_t> ptcl_data_dimensions_max {DataSpace::UNLIMITED,
                                                  ptcl_data_keys.size()};
    auto ptcl_data_space {
        DataSpace(ptcl_data_dimensions_min, ptcl_data_dimensions_max)};
    file->createDataSet<double>("particles", ptcl_data_space, ptcl_props)
        .createAttribute("properties", ptcl_data_keys);
  }

  // Random numbers
  if (random_numbers_output_enabled) {

    // randomNumbers dataset: actual random numbers data
    DataSetCreateProps r_props {};
    r_props.add(
        Chunking({chunk_size_in_rows(static_cast<size_t>(n_random_numbers) *
                                         sizeof(double),
                                     max_events_per_chunk),
                  static_cast<size_t>(n_random_numbers)}));
    std::vector<size_t> r_data_dimensions_min {
        0, static_cast<size_t>(n_random_numbers)};
    std::vector<size_t> r_data_dimensions_max {
        DataSpace::UNLIMITED, static_cast<size_t>(n_random_numbers)};
    auto r_data_space {DataSpace(r_data_dimensions_min, r_data_dimensions_max)};
    file->createDataSet<double>("randomNumbers", r_data_space, r_props);

    // weights dataset: phase-space weights data
    DataSetCreateProps w_props {};
    w_props.add(Chunking(
        {chunk_size_in_rows(sizeof(double), max_events_per_chunk), 1}));
    std::vector<size_t> w_data_dimensions_min {0, 1};
    std::vector<size_t> w_data_dimensions_max {DataSpace::UNLIMITED, 1};
    auto w_data_space {DataSpace(w_data_dimensions_min, w_data_dimensions_max)};
    file->createDataSet<double>("weights", w_data_space, w_props);

    // randomNumbersInfo dataset:
    // metadata for interpretation, one row per flavour process
    std::vector<std::vector<int>> rng_data;
    for (int i {0}; i < n_procs; i++) {
      // NOTE: for now, the number of random numbers is assumed to be the same
      // for all flavour processes
      rng_data.push_back(
          {i + 1, n_random_numbers, proc.n_active_helicities(i)});
    }
    auto rng_data_set = file->createDataSet<int>("randomNumbersInfo",
                                                 DataSpace::From(rng_data));
    rng_data_set.write(rng_data, transfer_props);
    rng_data_set.createAttribute("properties", LHEH5::random_number_keys());

  }
}

void Hdf5_writer::write_n(const Event_handle& evt, int n,
                          const MC_result&, long n_nonzero,
                          long n_trials, const Process& proc)
{
  assert(initialised);

  Timer timer;

  n_cached_batches++;

  if (!zero_weight_event_output_enabled && n_nonzero == 0) {
    n_zero_events += n_trials;
  }
  else {
    std::vector<size_t> trials;
    size_t trials_idx {0};
    if (!zero_weight_event_output_enabled) {
      // The trials of this batch, plus those of any preceding all-zero
      // batches, are spread over the events that actually get written out.
      trials = distribute_trials(evt, n, n_trials + n_zero_events, n_nonzero);
      n_zero_events = 0;
    }
    for (int i {0}; i < n; ++i) {

      if (!zero_weight_event_output_enabled && evt.h.w(i) == 0.0)
        continue;

      size_t n_evt_trials {1};
      if (!zero_weight_event_output_enabled)
        n_evt_trials = trials[trials_idx++];

      // start index in the particles dataset
      const size_t ptcl_start_idx {
          (n_written_across_all_ranks + evt_cache.size()) * n_ptcl_max};

      // fill event information
      evt_cache.push_back({
#if SHERPA_READIN_COMPAT_MODE
          static_cast<double>(1),
#else
          static_cast<double>(evt.event_proc_idx(i) + 1),
#endif
          static_cast<double>(evt.h.n_ptcl),
          // the format signals the absence of particles with a start of -1
          ptcl_output_enabled ? static_cast<double>(ptcl_start_idx) : -1.0,
          static_cast<double>(n_evt_trials),
          std::sqrt(evt.h.mu2(i)), // muq
          std::sqrt(evt.h.mu2(i)), // muf
          std::sqrt(evt.h.mu2(i)), // mur
          ew_alpha,
          evt.h.alpha_s(i),
          evt.h.w(i),
          evt.h.me2(i),
          evt.h.ps_w(i),
          });

      // fill particles information
      if (ptcl_output_enabled) {
        if (leading_colour_flow_output_enabled) {
          fill_leading_colour_information(evt, i, proc, colours, anticolours);
        }
        for (int p {0}; p < evt.n_ptcl(); ++p) {
          const bool is_incoming {p < 2};
          Ptcl_num ptcl_num {proc.flavour_process(evt.event_proc_idx(i))
                                 .unmapped_ptcl(evt.h.flav_channels(i), p)};
          int mother_p1 {0};
          int mother_p2 {0};
          int colour {0};
          int anticolour {0};
          Vec4 mom {evt.h.p(i, p)};
          if (is_incoming) {
            mom *= -1;
          }
          else {
            // outgoing particles have the incoming ones as mothers
            mother_p1 = 1;
            mother_p2 = 2;
          }
          if (leading_colour_flow_output_enabled) {
            colour = colours[p];
            anticolour = anticolours[p];
            if (is_incoming)
              std::swap(colour, anticolour);
          }
          ptcl_cache.push_back({
              static_cast<double>(ptcl_num),
              static_cast<double>(is_incoming
                                      ? Lhef_particle_status::incoming
                                      : Lhef_particle_status::outgoing),
              static_cast<double>(mother_p1),
              static_cast<double>(mother_p2),
              static_cast<double>(colour),
              static_cast<double>(anticolour),
              mom[1],
              mom[2],
              mom[3],
              mom[0],
              sm_properties::getInstance().hmass(ptcl_num),
              0,
              2 * spin(ptcl_num)
              });
        }
      }

      // fill random numbers and the corresponding Jacobian
      if (random_numbers_output_enabled) {

        // Random numbers
        random_numbers_cache.push_back(
            std::vector<double>(n_random_numbers, 0.0));
	int n_phase_space_random_numbers {n_random_numbers};
        if (hel_treatment == Helicity_treatment::sampled)
          n_phase_space_random_numbers--;
        for (int j {0}; j < n_phase_space_random_numbers; ++j)
          random_numbers_cache.back()[j] = evt.h.r(i, j);
        if (hel_treatment == Helicity_treatment::sampled) {
          if (zero_weight_event_output_enabled && evt.event_procs.empty()) {
            const int block {i / HELICITY_BLOCK_SIZE};
            random_numbers_cache.back().back() =
                evt.h.r_hel(block);
          }
          else {
            // If zero events have been filtered, or if the events have been
            // loaded from an Event_store,
            // then the random numbers for the helicity sampling
            // are not organized by helicity blocks anymore,
            // but have been copied for each event.
            random_numbers_cache.back().back() = evt.h.r_hel(i);
          }
        }

        // Jacobian for the unit hypercube automorphism psi
        weights_cache.push_back({evt.h.jacobian_psi(i)});
      }

      if (event_cache_size > 0 && evt_cache.size() == event_cache_size)
        flush_cache();
    }
  }

  if (batch_cache_size > 0 && n_cached_batches == batch_cache_size)
    flush_cache();

  write_events_duration += timer.elapsed();
}

void Hdf5_writer::write_remaining_n_zero_events()
{
  if (n_written_across_all_ranks == 0) {
    // If there are no nonzero events that have been written, there is no need
    // to increment the number of trial events. The result is zero in any case.
    return;
  }

  Mpi::all_sum_sizes(n_zero_events);

  if (n_zero_events == 0)
    return;

  // Adjust the n_trials entry of the last non-zero event to account
  // for the remaining n_zero_events.
  double last_evt_n_zero_events {-1.0};
  auto evt_data_set {file->getDataSet("events")};
  Selection last_evt_n_zero_events_sel =
      evt_data_set.select({n_written_across_all_ranks - 1, 3}, {1, 1});
  last_evt_n_zero_events_sel.read(last_evt_n_zero_events, transfer_props);
  last_evt_n_zero_events += static_cast<double>(n_zero_events);
  last_evt_n_zero_events_sel.write(last_evt_n_zero_events, transfer_props);

  n_zero_events = 0;
}

void Hdf5_writer::flush_cache()
{
    write_cache();
    clear_cache();
}

void Hdf5_writer::write_cache()
{
  const size_t n {evt_cache.size()};

#if MPI_FOUND && H5_HAVE_PARALLEL
  const int rank {Mpi::rank()};
  std::vector<int> n_all(Mpi::n_ranks(), n);
  // TODO: get rid of gather operations, which scale linearly with the number of
  // nodes (note that Sherpa currently uses the same algorithm, i.e. suffers
  // from the same problem, and the measurements seemed to indicate that this
  // strategy is fine up to a few thousand ranks, but nonetheless ...)
  Mpi::all_gather_i(n_all);
  const size_t n_total = std::reduce(n_all.begin(), n_all.end());
  size_t relative_evt_idx = std::reduce(n_all.begin(), n_all.begin() + rank);
  if (ptcl_output_enabled) {
    for (auto& evt : evt_cache) {
      evt[2] += relative_evt_idx * n_ptcl_max;
    }
  }
#else
  const size_t n_total {n};
  const size_t relative_evt_idx {0};
#endif

  if (n_total == 0)
    return;

  auto evt_data_set {file->getDataSet("events")};
  size_t n_evt_keys {LHEH5::pepper_event_keys().size()};
  evt_data_set.resize({n_written_across_all_ranks + n_total, n_evt_keys});
  const size_t absolute_evt_idx {n_written_across_all_ranks + relative_evt_idx};
  evt_data_set
    .select({absolute_evt_idx, 0}, {n, n_evt_keys})
    .write(evt_cache, transfer_props);

  if (ptcl_output_enabled) {
    auto ptcl_data_set {file->getDataSet("particles")};
    ptcl_data_set.resize(
        {(n_written_across_all_ranks + n_total) * n_ptcl_max, 13});
    ptcl_data_set
        .select({absolute_evt_idx * n_ptcl_max, 0}, {n * n_ptcl_max, 13})
        .write(ptcl_cache, transfer_props);
  }

  if (random_numbers_output_enabled) {

    // Random numbers
    auto r_data_set {file->getDataSet("randomNumbers")};
    r_data_set.resize({n_written_across_all_ranks + n_total,
                       static_cast<size_t>(n_random_numbers)});
    r_data_set
      .select({absolute_evt_idx, 0}, {n, static_cast<size_t>(n_random_numbers)})
      .write(random_numbers_cache, transfer_props);

    // Jacobian for the unit hypercube automorphism psi
    auto w_data_set {file->getDataSet("weights")};
    w_data_set.resize({n_written_across_all_ranks + n_total, 1});
    w_data_set.select({absolute_evt_idx, 0}, {n, 1})
        .write(weights_cache, transfer_props);
  }

  n_written_across_all_ranks += n_total;
}

void Hdf5_writer::clear_cache()
{
  evt_cache.clear();
  ptcl_cache.clear();
  random_numbers_cache.clear();
  weights_cache.clear();
  n_cached_batches = 0;
}
