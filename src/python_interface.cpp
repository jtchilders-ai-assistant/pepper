// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Joshua Isaacson
// SPDX-FileCopyrightText: © 2024 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Carla Lopez
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/python_interface.h"

#if pybind11_FOUND

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "mpi.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "settings_reader.h"
#include "sycl_engine/sycl_context.h"
#include "timing.h"

#include <pybind11/pybind11.h>
namespace py = pybind11;

namespace Pepper {

struct Pyper::Impl {

  typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ViewType;

  Impl(int& _argc, char** _argv)
  {

    Mpi::initialise_and_register_finalise();
    Timing::initialise();
    global_timer.reset();

    Timer timer;
    settings_reader.set_explicit_mc_target_required(false);
    settings_reader.read(settings, _argc, _argv, "pepper");
    Msg::configure(settings);
    Pepper_kokkos::initialise_and_register_finalise(settings, _argc, _argv);
    settings.resolve_device_specific_settings();

    if (Mpi::is_main_rank()) {
      Msg::print_banner();
      STATUS("Determine paths ...");
      if (settings_reader.did_read_from_stdin())
        INFO("Runcard: <standard input>");
      else if (!settings_reader.ini_path().empty())
        INFO("Runcard: ", settings_reader.ini_path());
      INFO("Data: ", settings.data_path);
      INFO("Cache: ", settings.phase_space.cache_path);
      VERBOSE("Done");
    }

    if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::info) {
      STATUS("Prepare parallel execution ...");
      Mpi::print_configuration(std::cerr);
      Pepper_kokkos::print_configuration(std::cerr);
      if (Pepper_kokkos::device_id() != -1)
        INFO("Kokkos device: #", Pepper_kokkos::device_id());
      VERBOSE("Done");
      VERBOSE("");
    }

    // Generator settings
    validate_and_sync_particle_properties_with_pdf_info(settings);
    sm_properties::getInstance().configure(settings);
    gen = std::make_unique<Generator>(settings);
    gen->set_rng_enabled(false);

    Timing::register_duration(
        {Timing::Task::Pyper, Timing::Task::Pyper_initialisation},
        timer.elapsed());
    pyper_time = timer.elapsed();

    batch_gen_data.targets = settings.mc_targets;
    batch_gen_data.batch_size = settings.batch_size;

    gen->set_mc_targets(batch_gen_data.targets);
    optimize();
    gen->initialise_io_for_batch_generation();
  }

  ~Impl()
  {
    gen->finalise_io_for_batch_generation(batch_gen_data);
    gen.reset();

    Timing::register_duration({Timing::Task::Pyper, Timing::Task::Pyper_rng},
                              rng_time);
    pyper_time += rng_time;
    Timing::register_duration({Timing::Task::Pyper}, pyper_time);
    Timing::register_duration({Timing::Task::Event_generation}, gen_time);
    Timing::finalise(global_timer.elapsed());

    // Duplicated code from main.cpp
    if (Mpi::is_main_rank()) {
      Citations::register_citation("Pepper v" PROJECT_VERSION,
                                   PEPPER_INSPIRE_TEXKEY);
      std::ofstream citations_file {"pepper_citations.tex"};
      Citations::print_citations(citations_file);
        settings_reader.write_resolved_settings();
      if (settings.diagnostics & Diagnostic::timing) {
        std::ofstream timers_file {Paths::process_diagnostics + "/timers.csv"};
        Timing::print_durations(timers_file);
      }
      if (settings.diagnostics != Diagnostic::none) {
        std::ofstream occurrences_file {Paths::process_diagnostics +
                                        "/occurrences.csv"};
        Run_statistics::print_occurrences(occurrences_file);
      }
    }
    STATUS("Finalizing Pepper ...");
    INFO("Please cite the references listed in \"pepper_citations.tex\".");
  }

  void process_batch(double* rans_ptr, std::size_t rns_data_size,
                     double* output_ptr, std::size_t output_data_size)
  {
    // We are entering a potentially long calculation,
    // let's release the Global Interpreter Lock temporarily.
    py::gil_scoped_release release;

    Timer timer;
    ViewType input_view(rans_ptr, rns_data_size);
    ViewType output_view(output_ptr, output_data_size);

    auto& evt_data = gen->event_data().device;
    const int phase_space_rand_numbers = evt_data.n_phase_space_random_numbers;
    const int batch_size = evt_data.batch_size;

    // Let the pointer to the event weights point to our output view.
    // Thus there is no need for a deep copy.
    evt_data.w = output_view;

    gen->fill_random_numbers(gen->event_data());
#if PEPPER_HAS_NATIVE_SYCL
    auto& queue = pepper::sycl_engine::queue();
    double* r_ptr = evt_data._r.data();
    const double* input_ptr = rans_ptr;
    const int n_mom = phase_space_rand_numbers * batch_size;
    queue.parallel_for(sycl::range<1>(n_mom), [=](sycl::id<1> idx) {
      const int i = idx[0];
      r_ptr[i] = input_ptr[i];
    });

    const int n_hel = evt_data.n_helicity_blocks;
    const int dst_base = (phase_space_rand_numbers + 3) * batch_size;
    queue.parallel_for(sycl::range<1>(n_hel), [=](sycl::id<1> idx) {
      const int i = idx[0];
      r_ptr[dst_base + i] = input_ptr[n_mom + i];
    });
#else
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy_mom(
        0, phase_space_rand_numbers * batch_size);
    Kokkos::parallel_for(
        "ReplaceMomentaValues", policy_mom, [=](const int idx) {
          evt_data.set_r_idx(idx, input_view(idx));
        });

    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy_hel(
        0, evt_data.n_helicity_blocks);
    Kokkos::parallel_for(
        "ReplaceHelicityValues", policy_hel, [=](const int iblock) {
          // based on set_r_hel
          int src_idx = phase_space_rand_numbers * batch_size + iblock;
          int dst_idx = (phase_space_rand_numbers + 3) * batch_size + iblock;
          evt_data.set_r_idx(dst_idx, input_view(src_idx));
        });
#endif
    // In-order queue: no host fence needed before generate_batch.

    rng_time += timer.elapsed();

    // Evaluation time is not included in the rng_timer
    timer.reset();
    gen->generate_batch(batch_gen_data);
    gen_time += timer.elapsed();
  }

  void optimize()
  {
    // We are entering a potentially long calculation,
    // let's release the Global Interpreter Lock temporarily.
    py::gil_scoped_release release;

    Timer timer;
    timer.reset();
    gen->find_active_helicity_configurations();
    gen->optimise_event_generation();
    timer.register_elapsed({Timing::Task::Optimisation});
    timer.reset();
    if (!settings.unweighting_disabled)
      gen->setup_and_optimise_event_unweighting();
    timer.register_elapsed({Timing::Task::Unweighting_setup});
    gen->reset_rng();
  }

  int* argc;
  char** argv {nullptr};
  Settings settings;
  std::unique_ptr<Generator> gen;
  Settings_reader settings_reader;
  MC_batch_generation_data batch_gen_data;
  Timer global_timer;
  double pyper_time = 0.0;
  double gen_time = 0.0;
  double rng_time = 0.0;
};

// Pyper class definitions
Pyper::Pyper(int& argc, char** argv)
{
  if (Mpi::is_initialised()) {
    throw std::runtime_error("MPI is already initialized. Please exit session "
                             "before creating a new one.");
  }

  pimpl = std::make_unique<Impl>(argc, argv);
  Event_handle& _evt = pimpl->gen->event_data();

  _n_batches = pimpl->settings.mc_targets.n_min_batches;
  _batch_size = pimpl->settings.batch_size;
  _helicity_blocks = _evt.device.n_helicity_blocks;
  _n_phase_space = _evt.device.n_phase_space_random_numbers;
  _rn_per_batch = _n_phase_space * _batch_size + _helicity_blocks;
  _rn_size = _evt.device._r.size();
  _n_flavor_process_groups = pimpl->gen->process_group().n_procs();
}

Pyper::~Pyper() = default;

std::string Pyper::version() { return Msg::version_string(); }

void Pyper::process_batch(uintptr_t input_data_ptr, std::size_t input_data_size,
                          uintptr_t output_data_ptr,
                          std::size_t output_data_size)
{
  double* input_ptr = reinterpret_cast<double*>(input_data_ptr);
  double* output_ptr = reinterpret_cast<double*>(output_data_ptr);

  if (input_data_size != _rn_per_batch) {
    throw std::runtime_error("Input data size does not match expected size: " +
                             std::to_string(input_data_size) +
                             " != " + std::to_string(_rn_per_batch));
  }

  if (output_data_size != _batch_size) {
    throw std::runtime_error("Output data size does not match expected size: " +
                             std::to_string(output_data_size) +
                             " != " + std::to_string(_batch_size));
  }

  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  pimpl->process_batch(input_ptr, input_data_size, output_ptr,
                       output_data_size);
}

uintptr_t Pyper::get_random_numbers_ptr()
{
  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  _rn_size = pimpl->gen->event_data().device._r.size();
  return reinterpret_cast<uintptr_t>(pimpl->gen->event_data().device._r.data());
}

void Pyper::set_flavor_process_group_index(int i)
{
  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  pimpl->gen->process_group().set_fixed_flavor_group_index(i);
}

int Pyper::flavor_process_group_index()
{
  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  return pimpl->gen->process_group().current();
}

std::string Pyper::flavor_process_group_name()
{
  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  return pimpl->gen->process_group().current_uid();
}

void Pyper::optimize()
{
  if (pimpl == nullptr) {
    throw std::runtime_error("Pyper instance has been finalized.");
  }
  pimpl->optimize();
}

void Pyper::finalize() { pimpl.reset(); }
} // namespace Pepper

#endif
