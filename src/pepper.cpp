// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "pepper/pepper.h"

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "system.h"
#include "timing.h"

Settings base_settings;
Timer timer;

std::string Pepper::version()
{
  return Msg::version_string();
}

Pepper::Process::Process(const std::string& process_spec)
{
  Settings s {base_settings};
  s.process_specs = {process_spec};
  pimpl = std::make_unique<Impl>(s);
}

struct Pepper::Initialization_settings::Impl {
  Impl(int& _argc, char** _argv) : argc {&_argc}, argv {_argv} {}
  int* argc;
  char** argv {nullptr};
  bool mpi_initialization_enabled {true};
  bool kokkos_initialization_enabled {true};
  bool me2_only {false};
};

struct Pepper::Process::Impl {
  Impl(const Settings& s) : settings {s}
  {
    validate_and_sync_particle_properties_with_pdf_info(settings);
    gen = std::make_unique<Generator>(settings, sm);
    gen->find_active_helicity_configurations();
  }
  Helicity_treatment helicity_treatment()
  {
    return gen->helicity_treatment();
  }
  std::vector<Vec4> generate_momenta()
  {
    return gen->generate_momenta();
  }
  std::vector<Vec4> momenta()
  {
    return gen->momenta();
  }
  double me2(const std::vector<Vec4>& momenta) const
  {
    return gen->me2(momenta);
  }
  double me2(const std::vector<Vec4>& momenta, int fixed_external_current_idx,
             const CVec4& fixed_external_current)
  {
    return gen->me2(momenta, fixed_external_current_idx,
                    fixed_external_current);
  }
  double me2(const std::vector<Random_number_sets>& included_random_number_sets,
             const std::vector<double>& random_numbers)
  {
    return gen->me2(included_random_number_sets, random_numbers);
  }
  void
  precalculate_all_external_states(const std::vector<Pepper::Vec4>& momenta)
  {
    gen->precalculate_all_external_states(momenta);
  }
  Pepper::CVec4 external_state(int ptcl_idx, char hel)
  {
    Helicity helicity {hel == '+' ? Helicity::plus : Helicity::minus};
    return gen->external_state(ptcl_idx, helicity);
  }
  Settings settings;
  SM_parameters sm;
  std::unique_ptr<Generator> gen;
};

Pepper::Helicity_treatment Pepper::Process::helicity_treatment()
{
  return pimpl->helicity_treatment();
}

std::vector<Pepper::Vec4> Pepper::Process::generate_momenta()
{
  return pimpl->generate_momenta();
}

std::vector<Pepper::Vec4> Pepper::Process::momenta()
{
  return pimpl->momenta();
}

double Pepper::Process::me2(const std::vector<Vec4>& momenta)
{
  return pimpl->me2(momenta);
}

double Pepper::Process::me2(const std::vector<Vec4>& momenta,
                            int fixed_external_current_idx,
                            const CVec4& fixed_external_current)
{
  return pimpl->me2(momenta, fixed_external_current_idx,
                    fixed_external_current);
}

double Pepper::Process::me2(
    const std::vector<Random_number_sets>& included_random_number_sets,
    const std::vector<double>& random_numbers)
{
  return pimpl->me2(included_random_number_sets, random_numbers);
}

void Pepper::Process::precalculate_all_external_states(
    const std::vector<Pepper::Vec4>& momenta)
{
  pimpl->precalculate_all_external_states(momenta);
}

Pepper::CVec4 Pepper::Process::external_state(int ptcl_idx, char hel)
{
  return pimpl->external_state(ptcl_idx, hel);
}

Pepper::Initialization_settings::Initialization_settings(int& argc, char** argv)
    : pimpl {std::make_unique<Impl>(argc, argv)}
{
}

int& Pepper::Initialization_settings::argc()
{
  return *pimpl->argc;
}

char** Pepper::Initialization_settings::argv()
{
  return pimpl->argv;
}

void Pepper::Initialization_settings::disable_mpi_initialization()
{
  pimpl->mpi_initialization_enabled = false;
}

void Pepper::Initialization_settings::disable_kokkos_initialization()
{
  pimpl->kokkos_initialization_enabled = false;
}

void Pepper::Initialization_settings::set_me2_only(bool enabled)
{
  pimpl->me2_only = enabled;
}

void Pepper::initialize(int& argc, char** argv)
{
  Initialization_settings init_settings {argc, argv};
  initialize(init_settings);
}

void Pepper::initialize(Initialization_settings& init_settings)
{
  // TODO: Reduce duplication between this and main & test/main
  if (init_settings.pimpl->mpi_initialization_enabled)
    Mpi::initialise_and_register_finalise();
  Timing::initialise();
  timer.reset();

  Settings& s {base_settings};

  s.process_specs = {"g g -> g g"};
  s.msg_verbosity = Msg::Verbosity::warn;
  s.helicity_settings.treatment = Helicity_treatment::summed;
  s.batch_size = 1;
  s.n_batches = 1;
  s.me2_only = init_settings.pimpl->me2_only;
  s.event_output_disabled = true;
  s.phase_space.use_cached_results_if_possible = false;
  s.cuts.ll_m2_min = 0.0;
  s.cuts.ll_m2_max = std::numeric_limits<double>::max();
  s.fixed_alpha_s = 0.118;

  // read command line arguments (with "pepper" as a prefix, e.g.
  // "--pepper-help") and an input file if present
  s.read(init_settings.argc(), init_settings.argv(), "pepper");
  Msg::configure(s);
  if (s.device_id != -1) {
    set_environment_variable(
        "KOKKOS_DEVICE_ID",
        std::to_string(s.device_id +
                       Mpi::rank() * s.device_id_increment_with_mpi_rank));
  }
  Pepper_kokkos::initialise_and_register_finalise(init_settings.argc(),
                                                  init_settings.argv());
  s.resolve_device_specific_settings();

  if (Mpi::is_main_rank())
    Msg::print_banner();

  if (Mpi::is_main_rank()) {
    Citations::register_citation("Pepper v" PROJECT_VERSION,
                                 PEPPER_INSPIRE_TEXKEY);
    std::ofstream citations_file {"pepper_citations.tex"};
    Citations::print_citations(citations_file);
    if (Msg::verbosity >= Msg::Verbosity::info)
      Run_statistics::print_occurrences(std::cerr);
    if (s.diagnostic_output_enabled) {
      s.write_resolved_settings();
      std::ofstream file {Paths::process_diagnostics + "/timers.csv"};
      Timing::print_durations(file);
    }
  }
}

void Pepper::finalize()
{
  Timing::finalise(timer.elapsed());
}

Pepper::Initialization_settings::Initialization_settings(Pepper::Initialization_settings&&) noexcept = default;
Pepper::Initialization_settings::~Initialization_settings() = default;
Pepper::Initialization_settings& Pepper::Initialization_settings::operator=(Pepper::Initialization_settings&&) noexcept = default;

Pepper::Process::Process(Pepper::Process&&) noexcept = default;
Pepper::Process::~Process() = default;
Pepper::Process& Pepper::Process::operator=(Pepper::Process&&) noexcept = default;
