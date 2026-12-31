// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "process.h"

#include "pepper/config.h"

#include "event_handle.h"
#include "flavour_process_spec.h"
#include "paths.h"
#include "process_kernel.h"
#include "rng.h"
#include "settings.h"
#include "utilities.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Pepper::Helicity_treatment;
using Pepper::Process_treatment;

namespace fs = std::filesystem;

Process::Process(Settings& s)
    : max_eps {s.max_eps},
      n_max_quark_pairs {s.n_max_quark_pairs},
      should_write_cached_results {s.phase_space.write_cached_results},
      dummy_averaging_factors_enabled {s.dummy_averaging_factors_enabled},
      dummy_symmetry_factors_enabled {s.dummy_symmetry_factors_enabled}
{
  // Intialise processes
  initialise_and_validate_processes_from_settings(s);

  // Create cache dir
  _paths = Paths::create_process_paths(s, *this);

  // Initialise color summers
  for (int i{0}; i < _n_procs; ++i)
    colour_summers.emplace_back(procs[i], perms[i].n_qcd(), s,
                                _paths.temp, _paths.logs);

  // Initialise helicity handling
  initialise_and_validate_helicity_handling(s);

  // Initialise phase-space generators
  initialise_and_validate_phase_space_generators(s);

  // Write out
  write_process_information_to_cache();
}

void Process::initialise_and_validate_processes_from_settings(Settings& s)
{
  if (s.process_specs.empty()) {
    ERROR("At least one process must be specified.");
    std::exit(1);
  }

  // if a process spec has no spaces, we'll try to find a corresponding process
  // spec file; if it has spaces, we parse the particles

  for (auto spec : s.process_specs) {
    trim(spec);
    bool is_partonic_spec {false};
    if (contains_path_separator(spec) || contains_extension_separator(spec)) {
      // Path separators and file extensions are not allowed
      // in a partonic process specification. Treat this as a process *file*.
      is_partonic_spec = false;
    }
    else if (contains_flavour_in_out_separator(spec)) {
      is_partonic_spec = true;
    }
    if (is_partonic_spec) {
      // treat this as a partonic channel
      Flavour_process_spec flav_proc_spec {spec};
      if (!is_process_with_particles_valid(flav_proc_spec))
        continue;
      if (!procs.empty())
        _uid.push_back(',');
      add_flavour_process(s, flav_proc_spec);
      _uid += procs.back().uid();
    }
    else {
      // treat this as a potential process file that contains groups of partonic
      // channels; curently, this is exclusive, i.e. one can not use other
      // process specs if also a process file is given
      if (!procs.empty()) {
        ERROR("Only one process file can be used.");
        std::exit(1);
      }
      add_processes_from_file_spec(s, spec);
    }
  }

  // make sure at least one process has been initialised
  if (procs.empty()) {
    ERROR("No process has been found.");
    std::exit(1);
  }

  n = procs.front().n_ptcl();
  _n_procs = procs.size();

  // Validate (and potentially adjust) settings for the constructed process
  const auto& smprops = sm_properties::getInstance();
  if (s.helicity_settings.parity_symmetric_summing()) {
    if (procs[0].n_lepton_neutrino_pairs() > 0 ||
        (procs[0].n_lepton_antilepton_pairs() > 0 &&
         smprops.hactive_particle(Z))) {
      WARN_ONCE(
          "Parity symmetric helicity summation "
          "(enabled by `p` in `helicity_summing_options`) can not be used "
          "for processes that involve EW interactions such as ",
          '"', procs[0], '"', ", and will thus be ignored.");
      s.helicity_settings.summing_options ^=
          Helicity_summing_option::parity_symmetric;
    }
  }
  if (s.helicity_settings.cached_summing()) {
    for (int p {0}; p < _n_procs; ++p) {
      int final_idx {-1};
      for (int perm_idx {0}; perm_idx < perms[p].n(); ++perm_idx) {
        const int final_idx_p {perms[p].get_final(perm_idx)};
        if (final_idx == -1) {
          final_idx = final_idx_p;
        }
        else if (final_idx_p != final_idx) {
          WARN_ONCE(
              "Cached helicity summation "
              "(enabled by `c` in `helicity_summing_options`) can not be used "
              "for certain W production processes such as ",
              '"', procs[p], '"', ", and will thus be ignored.");
          s.helicity_settings.summing_options ^=
              Helicity_summing_option::cached;
          goto done;
        }
      }
    }
done:;
  }

  if (_n_procs < 2)
    _treatment = Process_treatment::summed;
  selection_weights.resize(_n_procs, 1.0 / double(_n_procs));
}

void Process::initialise_and_validate_helicity_handling(Settings& s)
{
  // set up helicity masking
  const int n_helicities {
      Helicity_configurations {s.helicity_settings, n}.n_helicities()};
  helicities_masks.resize(_n_procs, Helicity_configurations_mask {n_helicities});
  if (s.helicity_settings.treatment == Helicity_treatment::fixed) {
    // there is no need to mask or load anything when the helicity configuration
    // is fixed
    should_optimise_active_helicities = false;
  }
  else if (s.phase_space.use_cached_results_if_possible) {
    // try to load helicity mask data from the cache
    fs::path helmask_path {_paths.cache + "/helicity_mask_v2"};
    if (fs::exists(helmask_path)) {
      VERBOSE("Will use cached helicity masks ...");
      try {
        std::ifstream file {helmask_path.string()};
        file.exceptions(std::ifstream::failbit);
        for (int p {0}; p < _n_procs; ++p) {
          for (int i {0}; i < n_helicities; ++i) {
            bool enabled {false};
            file >> enabled;
            helicities_masks[p].set_enabled(i, enabled);
          }
          VERBOSE(" -> ", procs[p].uid(),
                  ": #active helicities = ", helicities_masks[p].n_enabled());
        }
        initialise_helicity_selection_weights();
        should_optimise_active_helicities = false;
      }
      catch (const std::ios_base::failure& fail) {
        DEBUG("Caught exception: ", fail.what(), "\"");
        throw std::runtime_error {
            "Failed to read in cached helicity masks from \"" +
            helmask_path.string() + "\""};
      }
    }
  }
  if (should_optimise_active_helicities) {
    if (s.helicity_settings.cached_summing()) {
      for (int p {0}; p < _n_procs; ++p) {
        const int final_idx {perms[p].get_final(0)};
        // Disable all helicities with "-" at this position, because the
        // corresponding amplitudes are calculated along with the corresponding "+"
        // configuration at that index for cached summing, by re-using the (n -
        // 1)-current excluding the 1-current at this position (effectively doing
        // the final contraction of the BG recursion twice, without re-calculating
        // the unchanging (n - 1)-current unnecessarily).
        for (int i {0}; i < n_helicities; ++i) {
          if (calculate_helicity(i, final_idx) == Helicity::minus)
            helicities_masks[p].set_enabled(i, false);
        }
      }
    }
    if (s.helicity_settings.parity_symmetric_summing()) {
      for (int p {0}; p < _n_procs; ++p) {
        const int final_idx {perms[p].get_final(0)};
        int idx {0};
        // Do not use the same index as for cached summing, such that both
        // optimisations can be combined.
        while (idx == final_idx)
          idx++;
        // Disable all helicities with "-" at this position, because the
        // corresponding amplitudes are calculated along with the corresponding "+"
        // configuration at that index for parity-symmetric summing,
        // by simply making use of the fact that QCD and QED amplitudes are
        // symmetric under the parity transformation, i.e. symmetric under flipping
        // all helicities. Hence, we can calculate one half of the amplitudes, and
        // then multiply with a factor of 2.0 at the end.
        for (int i {0}; i < n_helicities; ++i) {
          if (calculate_helicity(i, idx) == Helicity::minus)
            helicities_masks[p].set_enabled(i, false);
        }
      }
    }
  }
}

void Process::initialise_and_validate_phase_space_generators(Settings& s)
{
  // The phase-space generator might not support/allow optimisation, adapt
  // settings accordingly. Note that we do keep reading cached results: the
  // selection weights stored in the cache (for the flavour processes and for
  // the helicity configurations) do not depend on the phase-space generator,
  // and they are needed to reproduce the run that a set of externally
  // provided phase-space points originates from.
  const bool can_be_optimised {ps_generator().allows_optimisation()};
  if (!can_be_optimised) {
    s.phase_space.write_cached_results = false;
    should_write_cached_results = false;
    should_optimise_event_generation = false;
    should_optimise_event_unweighting = false;
  }

  // the phase-space generator might not support/allow multiple flavour
  // processes
  if (_n_procs > 1 && !ps_generator().allows_multiple_flavour_processes()) {
    ERROR("The phase-space generator `", s.phase_space.generator,
          "' does not support multiple flavor processes.");
    std::exit(1);
  }

  // TODO: On MPI, we should load the data below only on the main rank, and
  // then broadcast, to reduce file I/O.
  bool did_read_event_generation_cache {false};
  if (s.phase_space.use_cached_results_if_possible) {

    // try to load event generation data from the cache
    fs::path evtgen_path {_paths.cache + "/event_generation"};
    if (fs::exists(evtgen_path)) {
      did_read_event_generation_cache = true;
      VERBOSE("Will use cached event generation optimization results ...");
      try {
        std::ifstream file {evtgen_path.string()};
        file.exceptions(std::ifstream::failbit);

        survey_data.read_optimisation_data(file, _n_procs);

        // print results
        VERBOSE("-> expected overall efficiency: ",
                survey_data.expected_efficiency * 100, " %");
        for (int i {0}; i < _n_procs; ++i) {
          VERBOSE("-> ", procs[i].uid(),
                  ": w_mean = ", survey_data.partial_mean_abs_weights[i]);
        }

        set_selection_weights_from_stream(file);

        for (int i {0}; i < _n_procs; ++i) {
          int n_hel_enabled {0};
          file >> n_hel_enabled;
          double sum {0.0};
          for (int j {0}; j < n_hel_enabled; ++j) {
            file >> procs[i].helicity_selection_weight(j);
            sum += procs[i].helicity_selection_weight(j);
          }
          for (int j {0}; j < n_hel_enabled; ++j) {
            procs[i].helicity_selection_weight(j) /= sum;
          }
        }
      }
      catch (const std::ios_base::failure& fail) {
        DEBUG("Caught exception: ", fail.what(), "\"");
        throw std::runtime_error {"Failed to read in cached event generation "
                                  "optimization data from \"" +
                                  evtgen_path.string() + "\""};
      }

      // Let the phase-space generator read in its cache (if any)
      for (int i {0}; i < _n_procs; ++i) {
        ps_generator(i).read_from_cache(_paths.cache, procs[i].uid());
      }

      should_optimise_event_generation = false;
    }

    // try to load unweighting data from the cache, if needed
    if (!s.unweighting_disabled) {
      fs::path unweighting_path {_paths.cache + "/event_unweighting"};
      if (fs::exists(unweighting_path)) {
        VERBOSE("Will use cached event unweighting optimization results ...");
        try {
          std::ifstream file {unweighting_path.string()};
          file.exceptions(std::ifstream::failbit);

          survey_data.read_integration_data(file, _n_procs);

          // print results
          VERBOSE("-> expected overall efficiency = ",
                  survey_data.expected_efficiency * 100, " %");
          for (int i {0}; i < _n_procs; ++i) {
            VERBOSE("-> ", procs[i].uid(),
                    ": w_max = ", survey_data.partial_max_weights[i]);
          }

          set_selection_weights_from_stream(file);

          for (int i {0}; i < _n_procs; ++i) {
            unweighters[i].w_max = survey_data.partial_max_weights[i] * sampling_factor(i);
          }

          should_optimise_event_unweighting = false;
        }
        catch (const std::ios_base::failure& fail) {
          DEBUG("Caught exception: \"", fail.what(), "\"");
          throw std::runtime_error {
              "Failed to read in cached unweighting setup data from \"" +
              unweighting_path.string() + "\""};
        }
      }
    }
  }

  // Warn if we are asked to re-evaluate externally provided phase-space points
  // without being able to restore how the original run sampled its flavour
  // processes and helicity configurations. The results would then differ from
  // that run event by event, even though the phase-space points are identical.
  if (!can_be_optimised && !did_read_event_generation_cache) {
    WARN("The phase-space generator `", s.phase_space.generator,
         "' provides externally generated phase-space points, but no cached"
         " optimization results were found in \"", _paths.cache,
         "\". The flavor-process and helicity selection weights therefore"
         " differ from the run that produced these points, and so will the"
         " event weights. Re-run with the process cache of the original run"
         " in place to reproduce it.");
  }
}

void Process::write_process_information_to_cache()
{
  // Write out all processes and all corresponding flavour processes
  if (!should_write_cached_results || !Mpi::is_main_rank())
    return;

  fs::path proc_info_path {_paths.cache + "/process_mappings"};
  std::ofstream file {proc_info_path};

  for (int i {0}; i < n_procs(); i++) {
    file << i << ", " << procs[i].uid() << std::endl;
    for (int j {0}; j < procs[i].n_channels(); j++) {
      file << i << ", " << j << " "
	   << procs[i][0 + j * n_ptcl()] << " "
	   << procs[i][1 + j * n_ptcl()] << " -> ";
      for (int k {2}; k < n_ptcl(); ++k)
        file << procs[i][k + j * n_ptcl()] << " ";
      file << '\n';
    }
  }
}

std::string process_file_name(std::string spec)
{
  // we allow the user to specify OL-like process specs, e.g. ppzjjj for "p p ->
  // Z j j j", translate this into our shorter filename convention, e.g. z3j.csv
  if (!begins_with(spec, "pp"))
    return spec;
  spec = spec.substr(2);

  // count and strip the trailing jets
  int n_jets {0};
  while (!spec.empty() && spec.back() == 'j') {
    spec.pop_back();
    n_jets++;
  }

  // translate the leading final state, using the first matching rule; note
  // that the four-lepton rules must precede the "ee" one, and that the
  // charge-specific W rules must precede the charge-summed one, as the latter
  // would otherwise already consume the leading "ee" or "W", respectively
  const std::vector<std::pair<std::string, std::string>> replacement_rules {
      {"eemumu", "eemumu"}, {"eeee", "eeee"}, {"ee", "z"}, {"Z", "z"},
      {"ev", "w"},          {"W-", "wm"},     {"W+", "wp"}, {"W", "w"}};
  for (const auto& [from, to] : replacement_rules) {
    if (begins_with(spec, from)) {
      spec.replace(0, from.length(), to);
      break;
    }
  }

  return spec + std::to_string(n_jets) + "j.csv";
}

void Process::add_processes_from_file_spec(const Settings& s, std::string spec)
{
  spec = process_file_name(spec);

  // search for the file, first locally, then in the data_path
  std::ifstream process_file;
  if (fs::exists(spec)) {
    process_file.open(spec);
  }
  else if (fs::exists(s.data_path / spec)) {
    process_file.open(s.data_path / spec);
  }
  else {
    ERROR("Process file `" + spec + "` not found.");
    std::exit(1);
  }

  std::string line;
  int current_flavour_process_index {-1};
  while (std::getline(process_file, line)) {
    if (line[0] == '#')
      continue;
    size_t delim_pos = line.find(',');
    int flavour_process_index = std::stoi(line.substr(0, delim_pos));
    const std::string proc_str {line.substr(delim_pos + 1)};
    const Flavour_process_spec flav_proc_spec {proc_str};
    if (!is_process_with_particles_valid(flav_proc_spec))
      continue;
    if (flavour_process_index != current_flavour_process_index) {
      // add new flavour process
      add_flavour_process(s, flav_proc_spec);
      current_flavour_process_index = flavour_process_index;
      DEBUG("Adding flavor process ", proc_str);
    }
    else {
      // add mapping
      try {
        procs.back().add_flavour_channel(flav_proc_spec);
      }
      catch (const std::invalid_argument& error) {
        ERROR("Invalid mapping in process file `" + spec + "`: " + error.what());
        std::exit(1);
      }
      DEBUG("-> Adding flavor channel ", proc_str);
    }
  }
  process_file.close();
  _uid = fs::path{spec}.stem();
}

void Process::add_flavour_process(const Settings& s,
                                  const Flavour_process_spec& spec)
{
  procs.emplace_back(spec);
  perms.emplace_back(procs.back());
  unweighters.emplace_back();
  ps_gens.emplace_back(create_phase_space_generator(s, procs.back()));

  // The auxiliary current region is sized once via Process::n_aux (channel 0),
  // but slot rows come from the selected channel's Permutations; this holds
  // because leptons are not remapped between flavour channels.
  if (perms.back().n_aux() != perms.front().n_aux())
    throw std::runtime_error(
        "Inconsistent auxiliary photon current counts across flavor "
        "channels.");
}

bool Process::is_process_with_particles_valid(
    const Flavour_process_spec& spec) const
{
  return spec.n_quark_pairs() <= n_max_quark_pairs;
}

void Process::start_active_helicity_optimisation()
{
}

void Process::stop_active_helicity_optimisation()
{
  if (should_write_cached_results && Mpi::is_main_rank()) {
    fs::path helmask_path {_paths.cache + "/helicity_mask_v2"};
    std::ofstream file {helmask_path.string()};
    for (int i {0}; i < _n_procs; ++i) {
      int n_helicites {static_cast<int>(helicities_masks[i].size())};
      for (int j {0}; j < n_helicites; ++j) {
        file << helicities_masks[i].enabled(j);
        if (j == n_helicites - 1)
          file << '\n';
        else
          file << ' ';
      }
    }
  }
  initialise_helicity_selection_weights();
}

void Process::start_optimisation()
{
  optimising = true;
  survey_data.start_optimisation(_n_procs);

  // init helicity optimisation
  // TODO: this should only happen in case we are helicity sampling, but
  // currently the process does not know about that ...
  for (int i {0}; i < _n_procs; ++i) {
    const size_t active_hels = helicities_masks[i].n_enabled();
    procs[i].helicity_mc_results().resize(active_hels);
    procs[i].init_default_selection_weights(active_hels);
  }
}

void Process::stop_optimisation()
{
  optimising = false;
  should_optimise_event_generation = false;
  survey_data.stop_optimisation();
  for (int i {0}; i < _n_procs; ++i) {
    ps_generator(i).stop_optimisation();
  }

  if (survey_data.result.n_trials == 0)
    return;

  for (int i {0}; i < _n_procs; ++i) {
    procs[i].helicity_mc_results().clear();
  }

  VERBOSE("Expected unweighting efficiencies per process:");
  for (int i {0}; i < _n_procs; ++i) {
    const double partial_phase_space_efficiency {
        static_cast<double>(survey_data.partial_iter_results[i].n_nonzero) /
        static_cast<double>(survey_data.partial_iter_results[i].n_trials)};
    VERBOSE(" -> ", procs[i].uid(), ": expected phase-space efficiency = ",
            partial_phase_space_efficiency * 100, " %");
  }

  INFO(" -> Expected overall phase-space efficiency: ",
       100 * survey_data.phase_space_efficiency, " %");

  write_event_generation_info_to_file();
}

void Process::start_integration()
{
  integrating = true;
  survey_data.start_integration(_n_procs);
}

void Process::stop_integration()
{
  integrating = false;
  should_optimise_event_unweighting = false;
  survey_data.stop_integration();

  if (survey_data.result.n_trials == 0)
    return;

  set_selection_weights_from_weight_maxima();

  // Print verbose info about weight maxima and expected unweighting
  // efficiencies.
  // Also calculate the overall expected unweighting efficiency.
  VERBOSE("Expected unweighting efficiencies per process:");
  double overall_efficiency {0.0};
  for (int i {0}; i < _n_procs; ++i) {
    const auto& res_i = survey_data.partial_abs_results[i];
    const double mean_weight_i = res_i.sum / res_i.n_nonzero;
    VERBOSE(" -> ", procs[i].uid(), ": expected unweighting efficiency = ",
            mean_weight_i / survey_data.partial_max_weights[i] * 100,
            " %, w_max = ", survey_data.partial_max_weights[i]);
    overall_efficiency += selection_weights[i] * mean_weight_i / survey_data.partial_max_weights[i];
  }
  survey_data.expected_efficiency =
      survey_data.phase_space_efficiency * overall_efficiency;

  INFO(" -> Expected overall unweighting efficiency: ",
       overall_efficiency * 100, " %");
  INFO(" -> Expected overall combined phase-space and unweighting efficiency: ",
       survey_data.expected_efficiency * 100, " %");

  write_event_unweighting_info_to_file();
}

void Process::write_event_unweighting_info_to_file()
{
  if (!should_write_cached_results || !Mpi::is_main_rank())
    return;

  fs::path unweighting_path {_paths.cache + "/event_unweighting"};
  std::ofstream file {unweighting_path.string()};
  file.precision(Paths::cache_precision);

  // write expected efficiency and Monte Carlo results
  survey_data.write_integration_data(file);

  // write partial max weights
  for (int i {0}; i < _n_procs; ++i)
    file << unweighters[i].w_max / sampling_factor(i) << '\n';

  // write process selection weights
  write_selection_weights_to_stream(file);
}

void Process::write_event_generation_info_to_file()
{
  if (!should_write_cached_results || !Mpi::is_main_rank())
    return;

  fs::path evtgen_path {_paths.cache + "/event_generation"};
  std::ofstream file {evtgen_path.string()};
  file.precision(Paths::cache_precision);

  // survey Monte Carlo results
  survey_data.write_optimisation_data(file);

  // process selection weights
  write_selection_weights_to_stream(file);

  // helicity selection weights
  for (int i {0}; i < _n_procs; ++i) {
    const int n_hel_enabled {helicities_masks[i].n_enabled()};
    file << n_hel_enabled << '\n';
    for (int j {0}; j < n_hel_enabled; ++j)
      file << procs[i].helicity_selection_weight(j) << '\n';
  }

  // phase-space generation integration results
  for (int i {0}; i < _n_procs; ++i)
    ps_generator(i).write_to_cache(_paths.cache, procs[i].uid());
}

void Process::start_iteration()
{
  survey_data.start_iteration(_n_procs);
}

void Process::stop_iteration()
{
  survey_data.stop_iteration();
  if (optimising) {
    survey_data.update_phase_space_efficiency();
    for (int i {0}; i < _n_procs; ++i) {
      ps_generator(i).optimise();
    }
  }
}

void Process::update_iter_stats(int n_trials, int n_passed)
{
  survey_data.update_iter_stats(_current, n_trials, n_passed);
}

void Process::update_iter_weights(double summed_weight, double ps_bias)
{
  if (summed_weight == 0.0)
    return;
  const double weight {summed_weight / sampling_factor()};
  survey_data.update_iter_weights(summed_weight, ps_bias);
  survey_data.update_partial_iter_weights(_current, weight, ps_bias);
  if (integrating) {
    survey_data.update_partial_max_weights(_current, weight, ps_bias);
  }
}

void Process::update_helicity_weights(Event_handle& evt) const
{
  RUN_KERNEL(update_helicity_weights_kernel, evt);
}

void Process::add_helicity_training_data_to_flavour_process(int helicity,
                                                            double weight)
{
  procs[_current].add_helicity_training_data(helicity, weight);
}

void Process::report_run_statistics() const
{
  for (int i {0}; i < _n_procs; ++i) {
    ps_gens[i]->report_run_statistics(procs[i]);
  }
}

void Process::initialise_helicity_selection_weights()
{
  // TODO: this should only happen in case we are helicity sampling, but
  // currently the process does not know about that ...
  for (int i {0}; i < _n_procs; ++i) {
    const size_t active_hels = helicities_masks[i].n_enabled();
    procs[i].init_default_selection_weights(active_hels);
  }
}

void Process::optimise_helicity_selection_weights() {
  for (auto& flavor_proc : procs)
    flavor_proc.set_selection_weights_from_variances();
}

int Process::max_n_perm() const
{
  int max_n {0};
  for (const auto& perm : perms)
    max_n = std::max(max_n, perm.n());
  return max_n;
}

int Process::max_n_perm_qcd() const
{
  int max_n {0};
  for (const auto& perm : perms)
    max_n = std::max(max_n, perm.n_qcd());
  return max_n;
}

int Process::max_n_active_helicities() const
{
  int max_n {0};
  for (const auto& mask : helicities_masks)
    max_n = std::max(max_n, mask.n_enabled());
  return max_n;
}

int Process::total_n_active_helicities() const
{
  int total_n {0};
  for (const auto& mask : helicities_masks)
    total_n += mask.n_enabled();
  return total_n;
}

void Process::update_particles(Event_handle& evt) const
{
  // TODO: We should try to extract `Flavour_process_data` and `Batch_data` from
  // `Event_handle`, perhaps even put them into shared memory when using
  // CUDA.
  for (int i {0}; i < evt.h.n_ptcl; ++i) {
    evt.h.ptcl(i) = procs[_current].particle_all_outgoing(i);
  }
  evt.push_particles_to_device();
}

void Process::ensure_particles_are_set(Event_handle& evt) const
{
  if (_last != -1)
    return;
  for (int i {0}; i < evt.h.n_ptcl; ++i) {
    evt.h.ptcl(i) = procs[0].particle_all_outgoing(i);
  }
  evt.push_particles_to_device();
}

void Process::update_enabled_helicities(Event_handle& evt) const
{
  helicities_masks[_current].update(evt);
}

void Process::update_helicity_selection_weights(Event_handle& evt) const
{
  for (int i {0}; i < n_active_helicities(); ++i) {
    evt.h.hel_selection_weights(i) =
        procs[_current].helicity_selection_weight(i);
  }
  evt.push_helicity_selection_weights_to_device();
}

void Process::full_reset()
{
  _current = -1;
  _last = -1;
  needs_reset = false;
}

void Process::reset()
{
  _current = -1;
  needs_reset = false;
}

bool Process::advance(Event_handle& evt, Rng& rng)
{
  if (needs_reset)
    return false;
  switch (_treatment) {
  case Process_treatment::summed: {
    if (_current == _n_procs - 1) {
      needs_reset = true;
      return false;
    }
    _current++;
    break;
  }
  case Process_treatment::sampled: {
    if (_next != -1) {
      _current = _next;
      _next = -1;
      needs_reset = true;
      break;
    }
    const double r {rng.d()};
    double selector {0.0};
    for (int i {0}; i < _n_procs; ++i) {
      selector += selection_weights[i];
      if (selector > r) {
        _current = i;
        break;
      }
    }
    needs_reset = true;
    break;
  }
  case Process_treatment::fixed: {
    _current = _fixed_index;
    needs_reset = true;
    break;
  }
  }

  if (_current != _last) {
    evt.proc_idx = _current;
    update_helicity_selection_weights(evt);
    update_enabled_helicities(evt);
    update_particles(evt);
    _last = _current;
  }
  return true;
}

void Process::set_selection_weights_from_means()
{
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] = std::abs(survey_data.partial_results[i].mean());
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::set_selection_weights_from_variances()
{
  // Check if every process has been reached; if not, skip the optimisation
  // and wait for more points, since the partial variances are not meaningful
  // yet (cf. the helicity selection weight analog in
  // Flavour_process::set_selection_weights_from_variances).
  for (int i {0}; i < _n_procs; ++i) {
    if (survey_data.partial_results[i].n_nonzero == 0)
      return;
  }
  // Use the (intensive) integrand standard deviation instead of the standard
  // deviation of the mean, such that the target allocation does not depend on
  // how many points each process has received so far; otherwise repeated
  // updates would feed back into themselves via the per-process trial numbers.
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] =
        pow(survey_data.partial_results[i].integrand_stddev(), 2.0 / 3.0);
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::enforce_minimum_selection_weight(double min_weight)
{
  const double equal_share {1.0 / _n_procs};

  // In principle the input should be normalized. Since this method
  // normalizes in the end, doing this to begin with cannot hurt.
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  if (!(sum > 0.0)) {
    WARN("Selection weights add up to ", sum, ", which leaves no process"
         " selectable. Falling back to an equal share.");
    std::fill(selection_weights.begin(), selection_weights.end(), equal_share);
  }
  else if (std::abs(sum - 1.0) > 1e-9) {
    WARN("Selection weights add up to ", sum, " instead of 1, so"
         " Process::advance() would not reach every process. Renormalising,"
         " but a caller has left them in an inconsistent state.");
    for (int i {0}; i < _n_procs; ++i)
      selection_weights[i] /= sum;
  }

  // The weights share a total probability of one, so no floor above an equal
  // share can ever be met; an iteration then has fewer batches than processes.
  if (min_weight > equal_share) {
    WARN("An iteration provides only ", 1.0 / min_weight, " batches for ",
         _n_procs, " processes, so a minimum selection weight of ", min_weight,
         " cannot be met. Falling back to an equal share, which means not every"
         " process is sampled in every iteration. Raise"
         " phase_space.integration.n_nonzero_min or lower batch_size to give"
         " each process a batch of its own.");
    min_weight = equal_share;
  }

  // Each process is either set to the minimum or left free to be rescaled.
  std::vector<bool> is_set_to_minimum(_n_procs, false);
  int n_set_to_minimum {0};
  double rescaling {1.0};

  while (true) {

    // Set every free process that sits below the minimum to the minimum.
    int n_newly_set {0};
    for (int i {0}; i < _n_procs; ++i) {
      if (!is_set_to_minimum[i] && selection_weights[i] < min_weight) {
        is_set_to_minimum[i] = true;
        ++n_newly_set;
      }
    }
    n_set_to_minimum += n_newly_set;

    // Nothing left below the minimum means the weights are final.
    if (n_newly_set == 0)
      break;

    // The processes held at the minimum claim this share of the total.
    const double claimed_by_minimum {n_set_to_minimum * min_weight};

    // The free processes divide up the remainder in proportion to their size.
    double free_weight_sum {0.0};
    for (int i {0}; i < _n_procs; ++i) {
      if (!is_set_to_minimum[i])
        free_weight_sum += selection_weights[i];
    }
    rescaling = (free_weight_sum > 0.0)
                    ? (1.0 - claimed_by_minimum) / free_weight_sum
                    : 0.0;

    // Rewrite the weights; the total is one again, but the free ones shrank
    // and may now sit below the minimum themselves, hence the next pass.
    for (int i {0}; i < _n_procs; ++i) {
      selection_weights[i] = is_set_to_minimum[i]
                                 ? min_weight
                                 : selection_weights[i] * rescaling;
    }
  }

  // No process was ever below the minimum, so the weights were left untouched.
  if (n_set_to_minimum == 0)
    return;

  VERBOSE("Enforced minimum selection weight ", min_weight, " for ",
          n_set_to_minimum, " distinct flavor configurations, rescaled others"
          " by ", rescaling);
}

void Process::set_selection_weights_from_weight_maxima()
{
  const auto& partial_max_weights {survey_data.partial_max_weights};
  if (partial_max_weights.size() != selection_weights.size())
    ERROR("Sizes of selection weights and max weights do not match.");
  const double sum {std::accumulate(partial_max_weights.cbegin(),
                                    partial_max_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i)
    selection_weights[i] = partial_max_weights[i] / sum;

  // TODO: Rename this function to reflect that it also updates the unweighting.
  // Note, that in our default case, sampling_factor = 1 / selection_weight,
  // and hence unweighters[i].w_max = sum.
  for (int i {0}; i < _n_procs; ++i) {
    unweighters[i].w_max = partial_max_weights[i] * sampling_factor(i);
  }
}

void Process::set_selection_weights_from_stream(std::istream& s)
{
  double sum {0.0};
  for (int i{0}; i < _n_procs; ++i) {
    s >> selection_weights[i];
    sum += selection_weights[i];
  }
  for (int i {0}; i < _n_procs; ++i)
    selection_weights[i] /= sum;
}

void Process::write_selection_weights_to_stream(std::ostream& s)
{
  for (int i{0}; i < _n_procs; ++i) {
    s << selection_weights[i] << '\n';
  }
}

bool Process::training_has_saturated() const
{
  for (int i {0}; i < _n_procs; ++i) {
    if(survey_data.partial_abs_results[i].sum == 0.0)
      return false;
  }
  return true;
}
