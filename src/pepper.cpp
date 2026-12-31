// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/pepper.h"

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "library_interface.h"
#include "mpi.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "print.h"
#include "settings.h"
#include "settings_reader.h"
#include "sm.h"
#include "timing.h"
#include "utilities.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

Settings base_settings;
Timer timer;

namespace {
// Each Pepper::Process::Impl constructed through the public API is given a
// unique index. Currently, this is only used to set a seed offset on top of the
// (run-wide) Settings::seed_offset, so that multiple processes draw from
// independent RNG streams. Stride by Mpi::n_ranks() so the per-rank offset that
// Rng adds later cannot collide across processes.
std::atomic<int> last_process_idx {0};

// The Settings_reader used by Pepper::initialize() outlives that call so
// each Pepper::Process can ask it to write its resolved runcard into its
// own (process-uid-keyed) cache directory. The standalone pepper binary
// owns its own Settings_reader in main.cpp and does not touch this one.
Settings_reader api_settings_reader;
} // namespace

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

Pepper::Process::Process(const std::string& process_spec,
                         int n_max_quark_pairs)
{
  if (n_max_quark_pairs < 0)
    throw std::invalid_argument {
        "Pepper::Process: n_max_quark_pairs must not be negative, got " +
        std::to_string(n_max_quark_pairs) + "."};
  Settings s {base_settings};
  s.process_specs = {process_spec};
  // Both are upper limits on the same quantity, so keep the stricter one.
  // A host application must not silently loosen a limit the user set in the
  // runcard, and the runcard must not loosen one the host needs in order to
  // stay consistent with its own process bookkeeping.
  s.n_max_quark_pairs = std::min(s.n_max_quark_pairs, n_max_quark_pairs);
  pimpl = std::make_unique<Impl>(s);
}

struct Pepper::Initialization_settings::Impl {
  Impl(int& _argc, char** _argv) : argc {&_argc}, argv {_argv} {}
  int* argc;
  char** argv {nullptr};
  bool mpi_initialization_enabled {true};
  bool kokkos_initialization_enabled {true};
  bool me2_only {false};
  double pt_min {20.0};
  double e_cms {13600.0};
  double y_max {6.0};
  double dR_min {0.4};
  double ll_m2_min {0.0};
  double ll_m2_max {std::numeric_limits<double>::infinity()};
  std::string pdfset;
  int pdfmember {0};
  std::optional<Electroweak_scheme> ew_scheme;
  std::optional<Gmu_cms_alpha_qed_convention> gmu_cms_alpha_qed_convention;
  std::optional<double> alpha_em;
  std::optional<double> alpha_s;
  std::optional<double> sin2_theta_w;
  std::optional<double> GF;
  std::map<Ptcl_num, double> masses;
  std::map<Ptcl_num, double> widths;
  std::optional<Scale_setter_spec> scale_setter;
  std::optional<Helicity_treatment> helicity_treatment;
  std::optional<long> batch_size;
  std::optional<std::string> phase_space_generator;
  Pepper::Verbosity verbosity {Pepper::Verbosity::warn};
};

struct Pepper::Process::Impl {
  Impl(const Settings& s) : settings {s}, idx {last_process_idx.fetch_add(1)}
  {
    STATUS("Initialize process ...");
    if (s.process_specs.size() == 1) {
      INFO("Process: \"", s.process_specs[0], "\" at √s = ", s.e_cms, " GeV");
    }
    else {
      INFO("Processes: ", s.process_specs);
      INFO("Center-of-mass energy: √s = ", s.e_cms, " GeV");
    }
    settings.seed_offset += idx * std::max(Mpi::n_ranks(), 1);
    if (Mpi::n_ranks() > 1)
      INFO("Seed offsets: ", s.seed_offset, "...",
           settings.seed_offset + Mpi::n_ranks());
    else
      INFO("Seed offset: ", settings.seed_offset);
    validate_and_sync_particle_properties_with_pdf_info(settings);
    sm_properties::getInstance().configure(settings);
    gen = std::make_unique<Generator>(settings);
    gen->find_active_helicity_configurations();
    lib = std::make_unique<Library_interface>(*gen);
    // Persist the resolved runcard for this process. We have to do this
    // here (not in Pepper::initialize) because the destination directory
    // is keyed by the process uid and only exists after the Generator
    // has run create_process_paths. The reader's `[main].process` entry
    // is shared across all Processes the API user constructs, so we
    // temporarily patch it to this Process's spec for the writeout.
    if (Mpi::is_main_rank()) {
      const auto& proc = gen->process_group();
      // The quark-pair limit may have been narrowed for this Process alone,
      // through the constructor overload taking it, which the reader never
      // sees. Report the effective value, so the file does not claim a
      // run-wide limit that this Process did not actually use. Skip it
      // entirely when nothing restricts it, rather than writing out the
      // sentinel.
      std::vector<Settings_reader::Setting_override> overrides;
      if (settings.n_max_quark_pairs != std::numeric_limits<int>::max()) {
        overrides.push_back({"main", "n_max_quark_pairs",
                             std::to_string(settings.n_max_quark_pairs)});
      }
      api_settings_reader.write_resolved_settings_with_process_override(
          proc.process_cache(), proc.process_temp(), settings.process_specs,
          overrides);
    }
  }
  std::string id() const
  {
    return gen->process_group().uid();
  }
  bool init_only() const { return settings.init_only; }
  Helicity_treatment helicity_treatment()
  {
    return gen->helicity_treatment();
  }
  std::vector<Vec4> generate_momenta()
  {
    return lib->generate_momenta();
  }
  std::vector<Vec4> momenta()
  {
    return lib->momenta();
  }
  double me2(const std::vector<Vec4>& momenta) const
  {
    return lib->me2(momenta);
  }
  double me2(const std::vector<Vec4>& momenta,
             const std::vector<int>& fixed_leg_indices,
             const std::vector<CVec4>& fixed_currents)
  {
    return lib->me2(momenta, fixed_leg_indices, fixed_currents);
  }
  double me2(const std::vector<Vec4>& momenta, const std::string& helicities)
  {
    return lib->me2(momenta, helicities);
  }
  double weight_from_random_numbers(
      const std::vector<Random_number_sets>& included_random_number_sets,
      const std::vector<double>& random_numbers)
  {
    return lib->weight_from_random_numbers(included_random_number_sets,
                                           random_numbers);
  }
  void me2_batch(std::size_t n_points, const double* momenta,
                 const std::vector<int>& fixed_leg_indices,
                 const std::complex<double>* fixed_currents, double* me2_out)
  {
    lib->me2_batch(n_points, momenta, fixed_leg_indices, fixed_currents,
                   me2_out);
  }
  void me2_batch(std::size_t n_points, const double* momenta,
                 const char* helicities, double* me2_out)
  {
    lib->me2_batch(n_points, momenta, helicities, me2_out);
  }
  void
  precalculate_all_external_states(const std::vector<Pepper::Vec4>& momenta)
  {
    lib->precalculate_all_external_states(momenta);
  }
  Pepper::CVec4 external_state(int ptcl_idx, char hel)
  {
    Helicity helicity {hel == '+' ? Helicity::plus : Helicity::minus};
    return lib->external_state(ptcl_idx, helicity);
  }
  std::size_t fill_lheh5_buffer(HighFive::File& file, std::size_t n_events)
  {
    return gen->fill_lheh5_buffer(file, n_events);
  }
  Settings settings;
  int idx {0};
  std::unique_ptr<Generator> gen;
  // Point-wise evaluations, using gen; must hence be destroyed before it.
  std::unique_ptr<Library_interface> lib;
};

std::string Pepper::Process::id() const
{
  return pimpl->id();
}

bool Pepper::Process::init_only() const
{
  return pimpl->init_only();
}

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
                            const std::vector<int>& fixed_leg_indices,
                            const std::vector<CVec4>& fixed_currents)
{
  return pimpl->me2(momenta, fixed_leg_indices, fixed_currents);
}

double Pepper::Process::me2(const std::vector<Vec4>& momenta,
                            const std::string& helicities)
{
  return pimpl->me2(momenta, helicities);
}

double Pepper::Process::weight_from_random_numbers(
    const std::vector<Random_number_sets>& included_random_number_sets,
    const std::vector<double>& random_numbers)
{
  return pimpl->weight_from_random_numbers(included_random_number_sets,
                                           random_numbers);
}

void Pepper::Process::me2_batch(std::size_t n_points, const double* momenta,
                                double* me2_out)
{
  pimpl->me2_batch(n_points, momenta, {}, nullptr, me2_out);
}

void Pepper::Process::me2_batch(std::size_t n_points, const double* momenta,
                                const std::vector<int>& fixed_leg_indices,
                                const std::complex<double>* fixed_currents,
                                double* me2_out)
{
  if (fixed_leg_indices.empty())
    throw std::invalid_argument {
        "Pepper::Process::me2_batch: no fixed leg indices given; use the "
        "overload without fixed currents instead."};
  pimpl->me2_batch(n_points, momenta, fixed_leg_indices, fixed_currents,
                   me2_out);
}

void Pepper::Process::me2_batch(std::size_t n_points, const double* momenta,
                                const char* helicities, double* me2_out)
{
  pimpl->me2_batch(n_points, momenta, helicities, me2_out);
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

std::size_t Pepper::Process::fill_lheh5_buffer(HighFive::File& file,
                                               std::size_t n_events)
{
  return pimpl->fill_lheh5_buffer(file, n_events);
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

void Pepper::Initialization_settings::set_pt_min(double pt)
{
  pimpl->pt_min = pt;
}

void Pepper::Initialization_settings::set_e_cms(double e_cms)
{
  pimpl->e_cms = e_cms;
}

void Pepper::Initialization_settings::set_y_max(double y)
{
  pimpl->y_max = y;
}

void Pepper::Initialization_settings::set_dR_min(double dR)
{
  pimpl->dR_min = dR;
}

void Pepper::Initialization_settings::set_ll_m2_min(double m2)
{
  pimpl->ll_m2_min = m2;
}

void Pepper::Initialization_settings::set_ll_m2_max(double m2)
{
  pimpl->ll_m2_max = m2;
}

void Pepper::Initialization_settings::set_pdf(const std::string& set,
                                              int member)
{
  pimpl->pdfset = set;
  pimpl->pdfmember = member;
}

void Pepper::Initialization_settings::set_ew_scheme(const std::string& scheme)
{
  pimpl->ew_scheme = to_electroweak_scheme(scheme);
}

void Pepper::Initialization_settings::set_gmu_cms_alpha_qed_convention(
    const std::string& convention)
{
  pimpl->gmu_cms_alpha_qed_convention
      = to_gmu_cms_alpha_qed_convention(convention);
}

void Pepper::Initialization_settings::set_alpha_em(double v)
{
  pimpl->alpha_em = v;
}

void Pepper::Initialization_settings::set_alpha_s(double v)
{
  pimpl->alpha_s = v;
}

void Pepper::Initialization_settings::set_sin2_theta_w(double v)
{
  pimpl->sin2_theta_w = v;
}

void Pepper::Initialization_settings::set_GF(double v)
{
  pimpl->GF = v;
}

void Pepper::Initialization_settings::set_particle_mass(int pdg_id, double mass)
{
  pimpl->masses[static_cast<Ptcl_num>(pdg_id)] = mass;
}

void Pepper::Initialization_settings::set_particle_width(int pdg_id,
                                                         double width)
{
  pimpl->widths[static_cast<Ptcl_num>(pdg_id)] = width;
}

void Pepper::Initialization_settings::set_scale_setter(const std::string& spec)
{
  pimpl->scale_setter = to_scale_setter_spec(spec);
}

void Pepper::Initialization_settings::set_helicity_treatment(
    Helicity_treatment t)
{
  pimpl->helicity_treatment = t;
}

void Pepper::Initialization_settings::disable_cuts()
{
  pimpl->pt_min = 0.0;
  pimpl->y_max = std::numeric_limits<double>::infinity();
  pimpl->dR_min = 0.0;
  pimpl->ll_m2_min = 0.0;
  pimpl->ll_m2_max = std::numeric_limits<double>::infinity();
  // The default (Chili) phase-space generator can not generate jets without
  // a minimum transverse momentum, so use Rambo instead.
  pimpl->phase_space_generator = "Rambo";
}

void Pepper::Initialization_settings::set_batch_size(long n)
{
  if (n <= 0)
    throw std::invalid_argument {
        "Pepper::Initialization_settings::set_batch_size: the batch size must "
        "be positive, got " +
        std::to_string(n) + "."};
  pimpl->batch_size = n;
}

void Pepper::Initialization_settings::set_verbosity(Pepper::Verbosity v)
{
  pimpl->verbosity = v;
}

void Pepper::initialize(int& argc, char** argv)
{
  Initialization_settings init_settings {argc, argv};
  initialize(init_settings);
}

void Pepper::initialize(Initialization_settings& init_settings)
{
  // Tag every line we print so that a host application embedding Pepper
  // (e.g. Sherpa) can distinguish our output from its own. Only set here,
  // because the standalone pepper binary uses the argc/argv overload via
  // its own main() path and should keep its output unprefixed.
  Msg::label_prefix = "[Pepper] ";

  // TODO: Reduce duplication between this and main & test/main
  if (init_settings.pimpl->mpi_initialization_enabled)
    Mpi::initialise_and_register_finalise();
  Timing::initialise();
  timer.reset();

  Settings& s {base_settings};

  s.process_specs = {"g g -> g g"};
  s.e_cms = init_settings.pimpl->e_cms;
  s.msg_verbosity = init_settings.pimpl->verbosity;
  s.helicity_settings.treatment = Helicity_treatment::summed;
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = init_settings.pimpl->me2_only;
  s.event_output_disabled = true;
  s.cuts.pT_min = init_settings.pimpl->pt_min;
  s.cuts.e_cms = init_settings.pimpl->e_cms;
  s.cuts.y_max = init_settings.pimpl->y_max;
  s.cuts.dR_min = init_settings.pimpl->dR_min;
  s.cuts.ll_m2_min = init_settings.pimpl->ll_m2_min;
  s.cuts.ll_m2_max = init_settings.pimpl->ll_m2_max;
  s.cuts.ll_pT_min = 0.0;
  if (!init_settings.pimpl->pdfset.empty()) {
    s.pdfset = init_settings.pimpl->pdfset;
    s.pdfmember = init_settings.pimpl->pdfmember;
  }

  // EW scheme and parameter overrides from the host application;
  // like PDF settings above, file-based settings may still override
  // these via the Settings_reader.
  if (init_settings.pimpl->ew_scheme)
    s.sm_params.ew_scheme = *init_settings.pimpl->ew_scheme;
  if (init_settings.pimpl->gmu_cms_alpha_qed_convention)
    s.sm_params.gmu_cms_alpha_qed_convention =
        *init_settings.pimpl->gmu_cms_alpha_qed_convention;
  if (init_settings.pimpl->alpha_em)
    s.sm_params.alpha_em = *init_settings.pimpl->alpha_em;
  if (init_settings.pimpl->alpha_s)
    s.fixed_alpha_s = *init_settings.pimpl->alpha_s;
  if (init_settings.pimpl->sin2_theta_w)
    s.sm_params.sin2_theta_w = *init_settings.pimpl->sin2_theta_w;
  if (init_settings.pimpl->GF)
    s.sm_params.GF = *init_settings.pimpl->GF;

  // Particle mass/width overrides from the host application; like the
  // EW knobs above, file-based settings may still override these via
  // the Settings_reader.
  for (const auto& [ptcl, m] : init_settings.pimpl->masses)
    s.sm_params.masses[ptcl] = m;
  for (const auto& [ptcl, w] : init_settings.pimpl->widths)
    s.sm_params.decay_widths[ptcl] = w;

  // Scale-setter override from the host application; same precedence
  // model as the other overrides above (file-based may still win).
  if (init_settings.pimpl->scale_setter)
    s.scale2 = *init_settings.pimpl->scale_setter;

  // Helicity-treatment override from the host application; same
  // precedence model as the other overrides above.
  if (init_settings.pimpl->helicity_treatment)
    s.helicity_settings.treatment = *init_settings.pimpl->helicity_treatment;

  // Batch-size override from the host application; same precedence model as
  // the other overrides above, i.e. `main.batch_size` (or the device-specific
  // `main.cpu`/`main.gpu` variants) set in a runcard still win.
  if (init_settings.pimpl->batch_size)
    s.batch_size = *init_settings.pimpl->batch_size;

  // Phase-space generator override from the host application; same
  // precedence model as the other overrides above.
  if (init_settings.pimpl->phase_space_generator)
    s.phase_space.generator = *init_settings.pimpl->phase_space_generator;

  // read command line arguments (with "pepper" as a prefix, e.g.
  // "--pepper-help") and an input file if present. The reader is a
  // file-scope static so each Pepper::Process can write its resolved
  // runcard into its own cache directory after construction.
  api_settings_reader.clear();
  api_settings_reader.set_explicit_mc_target_required(false);

  // Mirror the API-set values into the reader's INI structure before
  // reading the runcard, so they end up in the resolved runcard while
  // still being overridable by file or command-line settings (which
  // `read()` applies on top of the structure below). The exhaustive
  // listing here intentionally mirrors the API → base_settings block
  // above; if a new setter is added there, add a corresponding entry
  // here so it shows up in resolved.ini.
  {
    const auto& p = *init_settings.pimpl;
    api_settings_reader.set("main", "collision_energy", p.e_cms);
    api_settings_reader.set("main", "verbosity", to_string(p.verbosity));
    if (p.helicity_treatment) {
      const bool sum {*p.helicity_treatment == Helicity_treatment::summed};
      api_settings_reader.set("main", "helicity_summing",
                              sum ? "true" : "false");
    }
    if (p.scale_setter)
      api_settings_reader.set("main", "mu2", to_string(*p.scale_setter));
    if (p.batch_size)
      api_settings_reader.set("main", "batch_size",
                              std::to_string(*p.batch_size));
    if (p.phase_space_generator)
      api_settings_reader.set("phase_space", "integrator",
                              *p.phase_space_generator);
    api_settings_reader.set("cuts", "jets.pt_min", p.pt_min);
    api_settings_reader.set("cuts", "jets.y_max", p.y_max);
    api_settings_reader.set("cuts", "jets.dR_min", p.dR_min);
    if (p.ll_m2_min > 0.0)
      api_settings_reader.set("cuts", "ll.m_min", std::sqrt(p.ll_m2_min));
    if (std::isfinite(p.ll_m2_max))
      api_settings_reader.set("cuts", "ll.m_max", std::sqrt(p.ll_m2_max));
    if (!p.pdfset.empty()) {
      api_settings_reader.set("pdf", "set", p.pdfset);
      api_settings_reader.set("pdf", "member", std::to_string(p.pdfmember));
    }
    if (p.ew_scheme)
      api_settings_reader.set("model", "ew_scheme", to_string(*p.ew_scheme));
    if (p.alpha_em)
      api_settings_reader.set("model", "alpha_em", *p.alpha_em);
    if (p.alpha_s)
      api_settings_reader.set("model", "fixed_alpha_s", *p.alpha_s);
    if (p.sin2_theta_w)
      api_settings_reader.set("model", "sin2_theta_w", *p.sin2_theta_w);
    if (p.GF)
      api_settings_reader.set("model", "gf", *p.GF);
    for (const auto& [ptcl, m] : p.masses)
      api_settings_reader.set("model", string_from_particle(ptcl) + ".mass", m);
    for (const auto& [ptcl, w] : p.widths)
      api_settings_reader.set("model", string_from_particle(ptcl) + ".width",
                              w);
    if (p.me2_only)
      api_settings_reader.set("dev", "me2_only", "true");
  }

  api_settings_reader.read(s, init_settings.argc(), init_settings.argv(),
                           "pepper");
  Msg::configure(s);
  Pepper_kokkos::initialise_and_register_finalise(s, init_settings.argc(),
                                                  init_settings.argv());
  s.resolve_device_specific_settings();

  if (Mpi::is_main_rank())
    Msg::print_banner();

  if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::info) {
    STATUS("Prepare parallel execution ...");
    Mpi::print_configuration(std::cerr);
    Pepper_kokkos::print_configuration(std::cerr);
    if (Kokkos::device_id() != -1)
      INFO("Kokkos device: #", Kokkos::device_id());
    VERBOSE("Done");
    VERBOSE("");
  }

  // Warn about the phase-space generator switch made by disable_cuts(), unless
  // a runcard has selected another generator.
  if (init_settings.pimpl->phase_space_generator &&
      case_insensitive_equal(s.phase_space.generator,
                             *init_settings.pimpl->phase_space_generator))
    WARN("Since cuts have been disabled using "
         "Pepper::Initialization_settings::disable_cuts(), the Rambo "
         "phase-space generator is used, because the default one (Chili) "
         "requires a minimum jet transverse momentum. Phase-space points "
         "generated by Pepper, e.g. by "
         "Pepper::Process::weight_from_random_numbers(), are hence sampled "
         "less efficiently. Select another phase-space generator in a "
         "runcard (phase_space.integrator) to override this.");

  if (Mpi::is_main_rank()) {
    Citations::register_citation("Pepper v" PROJECT_VERSION,
                                 PEPPER_INSPIRE_TEXKEY);
    std::ofstream citations_file {"pepper_citations.tex"};
    // The resolved runcard is written per Pepper::Process, see
    // Pepper::Process::Impl, because its destination depends on the
    // process-uid-keyed cache directory. Per-process diagnostics (e.g.
    // timers, occurrences) are not yet wired through the API at all.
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
