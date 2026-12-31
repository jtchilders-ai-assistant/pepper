// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Carla Lopez
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "settings_reader.h"

#include "argument_parser.h"
#include "paths.h"
#include "settings.h"
#include "system.h"
#include "utilities.h"

#include <cassert>
#include <stdexcept>
#include <sstream>

// Helper class to check a user-provided key against other keys, allowing for
// the distinction between a main key and some aliases.
class Settings_key {
public:
  Settings_key(std::string_view _key) : key {_key} {}
  bool equals(std::string_view main,
              const std::vector<std::string_view>& aliases = {})
  {
    _checked_main_keys.push_back(std::string {main});
    if (case_insensitive_equal(key, main))
      return true;
    return std::any_of(aliases.cbegin(), aliases.cend(),
                       [this](std::string_view alias) {
                         return case_insensitive_equal(key, alias);
                       });
  }
  const std::vector<std::string>& checked_main_keys()
  {
    return _checked_main_keys;
  }

private:
  std::string key;
  std::vector<std::string> _checked_main_keys;
};

void print_help_and_exit_with_error(const Argument_parser& parser)
{
  assert(Mpi::is_main_rank());
  std::cerr << parser;
  Mpi::exit_with_error();
}

void throw_unknown_setting_section_exception(
    const std::string& section, const std::vector<std::string>& valid_keys)
{
  assert(Mpi::is_main_rank());
  std::stringstream ss;
  ss << "Unknown settings section [" << section << ']';
  auto match {best_fuzzy_match(section, valid_keys, 50)};
  if (match != std::nullopt)
    ss << ". Did you mean [" << match->first << "]?";
  throw std::invalid_argument {ss.str()};
}

void throw_unknown_setting_exception(
    const std::string& section, const std::string& key,
    const std::vector<std::string>& valid_keys)
{
  assert(Mpi::is_main_rank());
  std::stringstream ss;
  ss << "Unknown setting \"" << key << "\" (in the [" << section
     << "] section)";
  auto match {best_fuzzy_match(key, valid_keys, 50)};
  if (match != std::nullopt)
    ss << ". Did you mean \"" << match->first << "\"?";
  throw std::invalid_argument {ss.str()};
}

bool stob(const std::string& s)
{
  if (case_insensitive_equal(s, "false") || case_insensitive_equal(s, "no") ||
      case_insensitive_equal(s, "none") || s == "0") {
    return false;
  }
  return true;
}

long parse_long_with_suffix(const std::string& s)
{
  size_t idx = 0;
  double value = std::stod(s, &idx);

  auto check_and_cast = [](double val) -> long {
    // The comparison against the maximum is inclusive, because the double
    // that `long`'s maximum converts to is the first power of two beyond it,
    // and hence is out of range itself.
    if (val >= static_cast<double>(std::numeric_limits<long>::max()) ||
        val < static_cast<double>(std::numeric_limits<long>::min())) {
      throw std::out_of_range("Value out of integer range");
    }
    return static_cast<long>(val);
  };

  // There is no suffix, return immediately.
  if (idx == s.size()) {
    return check_and_cast(value);
  }

  // There is a one-character suffix which we might interpret as a multiplier.
  if (idx + 1 == s.size()) {
    char suf = s[idx];
    switch (suf) {
    case 'k':
    case 'K':
      value *= 1e3;
      break;
      // Even though "m" would be "milli" according to the SI standard,
      // we interpret it here as "M"/"mega",
      // because this is the more user-friendly choice in this context.
      // After all, when specifying an integer,
      // using "milli" does not make a lot of sense.
    case 'm':
    case 'M':
      value *= 1e6;
      break;
    case 'g':
    case 'G':
    case 'b':
    case 'B':
      value *= 1e9;
      break;
    case 't':
    case 'T':
      value *= 1e12;
      break;
    default:
      throw std::invalid_argument("Unknown numeric suffix character \"" +
                                  s.substr(idx) + "\"");
    }
    return check_and_cast(value);
  }

  // There is a multi-character suffix.
  throw std::invalid_argument("Unknown numeric suffix \""
                              + s.substr(idx) + "\"");
}

int parse_int_with_suffix(const std::string& s)
{
  const long value {parse_long_with_suffix(s)};
  if (value > std::numeric_limits<int>::max() ||
      value < std::numeric_limits<int>::min()) {
    throw std::out_of_range("Value out of integer range");
  }
  return static_cast<int>(value);
}

using namespace Pepper;

void Settings_reader::read(Settings& s, int argc, char** argv, const std::string& argprefix)
{
  // The parsing logic is as follows:
  // 1. Read positional cmd line argument to possibly override the ini file path.
  // 2. Write ini file contents into the ini structure.
  // 3. Read optional cmd line arguments and if present, override the
  //    corresponding ini structure fields.
  // 4. Finally we can parse the string-typed ini structure fields into typed
  //    Setting data members.
  // Note that we ignore ArgumentParser's typed parsing capabilities on
  // purpose, because we anyway need to parse string-typed ini structure
  // fields.

  // To add a command line argument, do the following steps:
  // 1. Call `parser.add_argument(...)`.
  // 2. Check if it's available and if yes, write its value into
  //    `ini_structure`, choosing an appropriate section and key within
  //    that section.
  // 3. Extend the parsing logic for `ini_structure` to treat the new key,
  //    probably writing it into a member variable of Settings for later
  //    usage.
  // 4. Update documentation (manpages, manual, ...)

  if (Mpi::is_main_rank()) {
    const std::string program_name {argc == 0 ? "pepperlib"
                                              : fs::path(argv[0]).filename()};
    Argument_parser parser(program_name, argprefix);
    parser.set_exit_handler([] { Mpi::exit_with_success(); });

    parser.add_runcard_path_argument(Paths::default_runcard);

    // declare main options
    parser.add_argument("-p", "--process")
        .help("select process");
    parser.add_argument("-b", "--batch-size")
        .help("set event batch size");
    parser.add_argument("-n", "--n-batches")
        .help("set min. number of event batches");
    parser.add_argument("-N", "--n-events")
        .help("set min. number of (non-zero) events");
    parser.add_argument("-S", "--rel-stddev")
        .help("set max. relative standard deviation");
    parser.add_argument("-q", "--quiet")
        .help("use minimum output verbosity")
        .implicit_value(true);
    parser.add_argument("-V", "--verbose")
        .help("use high output verbosity")
        .implicit_value(true);
    parser.add_argument("-d", "--debug")
        .help("use maximum output verbosity")
        .implicit_value(true);
    auto& color_arg =
    parser.add_argument("--color")
        .help("configure the use of colors in output")
        .choices("auto", "always", "never");
    parser.add_hidden_alias_for(color_arg, "--colour");
    auto& force_color_arg =
    parser.add_argument("--force-color")
        .help("always use colored output")
        .implicit_value(true);
    parser.add_hidden_alias_for(force_color_arg, "--force-colour");
    auto& no_color_arg =
    parser.add_argument("--no-color")
        .help("never use colored output")
        .implicit_value(true);
    parser.add_hidden_alias_for(no_color_arg, "--no-colour");
    auto& device_id_arg =
    parser.add_argument("-D", "--device-id")
        .help("select GPU device ID");
    parser.add_hidden_alias_for(device_id_arg, "--device");
    parser.add_argument("-s", "--seed")
        .help("select random generator seed (offset)");
    parser.add_argument("-e", "--collision-energy")
        .help("set collision energy (GeV)");
    parser.add_argument("--helicity-summing")
        .help("enable helicity summing")
        .implicit_value(true);
    parser.add_argument("-O", "--helicity-summing-options")
        .help("configure helicity summing");
    parser.add_argument("--helicity-sampling")
        .help("enable helicity sampling")
        .implicit_value(true);

    // declare events options
    parser.add_argument("-Q", "--output-disabled")
        .help("disable event output")
        .implicit_value(true);
    parser.add_argument("-l", "--lhef")
        .help("use LHEF instead of HepMC3 output")
        .implicit_value(true);
    parser.add_argument("-o", "--output")
        .help("set event output path");
    parser.add_argument("-z", "--zero-weight-output-enabled")
        .help("enable zero-weight event output")
        .implicit_value(true);
    parser.add_argument("-w", "--unweighting-disabled")
        .help("disable event unweighting")
        .implicit_value(true);
    parser.add_argument("--particle-output-disabled")
        .help("disable particle output")
        .implicit_value(true);
    auto& lc_flow_output_arg =
    parser.add_argument("--leading-color-flow-output-disabled")
        .help("disable leading color flow output")
        .implicit_value(true);
    parser.add_hidden_alias_for(lc_flow_output_arg,
                                "--leading-colour-flow-output-disabled");
    parser.add_argument("--event-cache-size")
        .help("set the target size in bytes of the in-memory event cache");
    parser.add_argument("--random-number-output-enabled")
        .help("enable random number output")
        .implicit_value(true);

    // declare phase space options
    parser.add_argument("-P", "--psi")
        .help("select phase space integrator");

    // declare dev options
    parser.add_argument("-g", "--diagnostic-output-enabled")
        .help("enable diagnostic output")
        .implicit_value(true);
    parser.add_argument("--diagnostics")
        .help("enable specific diagnostic output");
    parser.add_argument("--me2-only")
        .help("integrate over |ME|^2 only")
        .implicit_value(true);
    auto& dummy_color_factors_arg =
    parser.add_argument("--dummy-color-factors-allowed")
        .help("set color factors to `1' if no color factor file is found")
        .implicit_value(true);
    parser.add_hidden_alias_for(dummy_color_factors_arg,
                                "--dummy-colour-factors-allowed");
    parser.add_argument("--dummy-averaging-factors-enabled")
        .help("set initial state averaging factors to `1'")
        .implicit_value(true);
    parser.add_argument("--dummy-symmetry-factors-enabled")
        .help("set initial and final state symmetry factors to `1'")
        .implicit_value(true);
    parser.add_argument("--fixed-helicities")
        .help("select a fixed helicity configuration");

    parser.add_argument("--settings")
        .append()
        .help("comma-separated list of settings [section.]key=value[,...]");

    // parse command line arguments
    try {
      auto unknown_args = parser.parse_known_args(argc, argv);
      for (const auto& arg : unknown_args) {
        static const std::string kokkos_prefix {"--kokkos-"};
        if (arg.compare(0, kokkos_prefix.size(), kokkos_prefix) != 0) {
          throw std::runtime_error("Unknown argument: " + arg);
        }
      }
    }
    catch (const std::runtime_error& err) {
      ERROR(err.what());
      print_help_and_exit_with_error(parser);
      std::cerr << parser;
      Mpi::exit_with_error();
    }

    // get runcard path ("-" and "" are both interpreted as no input from file)
    _ini_path = parser.runcard_path();
    if (_ini_path == "-")
      _ini_path = "";

    // load runcard data from stdin, if available
    _did_read_from_stdin = stdin_has_data();
    if (_did_read_from_stdin) {
      if (!_ini_path.empty() && parser.runcard_path_is_used()) {
        ERROR("It is not possible to provide runcard data via standard input"
              " (e.g. through a UNIX pipe), and to specify a runcard file"
              " (here: `", _ini_path, "', at the same time.");
        Mpi::exit_with_error();
      }
      // write input data to a temporary file that we will read in again below
      // (because mINI does not provide API to read from a stream,
      // but only from a file given a filename)
      fs::create_directories(Paths::temp);
      const fs::path tmp_path {Paths::temp_stdin_runcard};
      std::ofstream outfile(tmp_path, std::ios::binary);
      outfile << std::cin.rdbuf();
      outfile.close();
      _ini_path = tmp_path;
    }

    // open runcard file
    if (_ini_path != "") {
      if (fs::exists(_ini_path)) {
        // First create a copy of the runcard file to the process cache directory
        fs::path storage_path {fs::path {Paths::temp_original_runcard}};
        fs::copy(_ini_path, storage_path, fs::copy_options::update_existing);
        // Open the copy
        ini_file = std::make_shared<mINI::INIFile>(storage_path);
      }
      else if (parser.runcard_path_is_used()) {
        ERROR("There is no file at the given runcard path `", _ini_path, "'.");
        Mpi::exit_with_error();
      }
      else {
        _ini_path = "";
      }
    }

    // load runcard settings
    if (ini_file)
      ini_file->update(ini_structure);

    // write main options to ini structure
    if (auto fn = parser.present("--process")) {
      ini_structure["main"]["process"] = *fn;
    }
    if (auto fn = parser.present("--batch-size")) {
      ini_structure["main"]["batch_size"] = *fn;
      ini_structure["main.cpu"].remove("batch_size");
      ini_structure["main.gpu"].remove("batch_size");
    }
    if (auto fn = parser.present("--n-batches")) {
      ini_structure["main"]["n_batches"] = *fn;
    }
    if (auto fn = parser.present("--n-events")) {
      ini_structure["main"]["n_events"] = *fn;
    }
    if (auto fn = parser.present("--rel-stddev")) {
      ini_structure["main"]["rel_stddev"] = *fn;
    }
    int n_verbosity_flags {0};
    if (parser.is_used("--quiet")) {
      n_verbosity_flags++;
      ini_structure["main"]["verbosity"] = "warn";
    }
    if (parser.is_used("--verbose")) {
      n_verbosity_flags++;
      ini_structure["main"]["verbosity"] = "verbose";
    }
    if (parser.is_used("--debug")) {
      n_verbosity_flags++;
      ini_structure["main"]["verbosity"] = "debug";
    }
    if (n_verbosity_flags > 1) {
      ERROR("Only one of --quiet|-q, --verbose|-v, or --debug|-d may be used.");
      print_help_and_exit_with_error(parser);
    }
    int n_colour_flags {0};
    if (auto fn = parser.present("--color")) {
      n_colour_flags++;
      ini_structure["main"]["color"] = *fn;
    }
    if (parser.is_used("--no-color")) {
      n_colour_flags++;
      ini_structure["main"]["color"] = "never";
    }
    if (parser.is_used("--force-color")) {
      n_colour_flags++;
      ini_structure["main"]["color"] = "always";
    }
    if (n_colour_flags > 1) {
      ERROR("Only one of --color=value, --force-color, or --no-color may be used.");
      print_help_and_exit_with_error(parser);
    }
    if (auto fn = parser.present("--device-id")) {
      ini_structure["main"]["device_id"] = *fn;
    }
    if (auto fn = parser.present("--seed")) {
      ini_structure["main"]["seed"] = *fn;
    }
    if (auto fn = parser.present("--collision-energy")) {
      ini_structure["main"]["collision_energy"] = *fn;
    }
    if (parser.is_used("--helicity-summing")) {
      ini_structure["main"]["helicity_summing"] = "true";
    }
    if (auto fn = parser.present("--helicity-summing-options")) {
      ini_structure["main"]["helicity_summing_options"] = *fn;
    }
    if (parser.is_used("--helicity-sampling")) {
      ini_structure["main"]["helicity_summing"] = "false";
    }
    if (auto fn = parser.present("--fixed-helicities")) {
      ini_structure["main"]["fixed_helicities"] = *fn;
    };

    // write events options to ini structure
    if (auto fn = parser.present("--output")) {
      ini_structure["events"]["output_path"] = *fn;
    }
    if (parser.is_used("--zero-weight-output-enabled")) {
      ini_structure["events"]["zero_weight_output_disabled"] = "false";
    }
    if (parser.is_used("--unweighting-disabled")) {
      ini_structure["events"]["unweighting_disabled"] = "true";
    }
    if (parser.is_used("--output-disabled")) {
      ini_structure["events"]["output_disabled"] = "true";
    }
    if (parser.is_used("--lhef")) {
      ini_structure["events"]["lhef"] = "true";
    }
    if (parser.is_used("--particle-output-disabled")) {
      ini_structure["events"]["particles_output_enabled"] = "false";
    }
    if (parser.is_used("--leading-color-flow-output-disabled")) {
      ini_structure["events"]["leading_color_flow_output_enabled"] = "false";
    }
    if (parser.is_used("--random-number-output-enabled")) {
      ini_structure["events"]["random_numbers_output_enabled"] = "true";
    }
    if (auto fn = parser.present("--event-cache-size")) {
      ini_structure["events"]["cache_size"] = *fn;
    }

    // write phase space options to ini structure
    if (auto fn = parser.present("--psi")) {
      ini_structure["phase_space"]["integrator"] = *fn;
    };

    // Write dev options to INI structure
    if (auto fn = parser.present("--diagnostics")) {
      ini_structure["dev"]["diagnostics"] = *fn;
    }
    else if (parser.is_used("--diagnostic-output-enabled")) {
      // The newer more fine-grained `--diagnostics` option takes precedence,
      // but we still allow to use the older `--diagnostic-output-enabled`.
      ini_structure["dev"]["diagnostics"] = "all";
    };
    if (parser.is_used("--me2-only")) {
      ini_structure["dev"]["me2_only"] = "true";
    };
    if (parser.is_used("--dummy-color-factors-allowed")) {
      ini_structure["dev"]["dummy_color_factors_allowed"] = "true";
    };
    if (parser.is_used("--dummy-averaging-factors-enabled")) {
      ini_structure["dev"]["dummy_averaging_factors_enabled"] = "true";
    };
    if (parser.is_used("--dummy-symmetry-factors-enabled")) {
      ini_structure["dev"]["dummy_symmetry_factors_enabled"] = "true";
    };

    // Add settings provided by the user via the `--settings` switch.
    add_settings_from_args(parser);

    // Before iterating over the sections in the runcard, we sort them. The
    // reason is that we want to handle a subsection a.b after handling its main
    // section a. That way, settings in the subsection always take precedence,
    // regardless of the order in the file.
    std::vector<std::string> sections;
    for (const auto& [section, collection] : ini_structure) {
      sections.push_back(section);
    }
    std::sort(sections.begin(), sections.end());

    // now iterate over the sorted runcard sections
    for (const auto& section : sections) {
      // println("[", section, "]");

      for (auto const& [key, value] : ini_structure[section]) {
        // println(key, " = ", value);

        Settings_key section_key {section};
        if (section_key.equals("main")) {
          Settings_key s_key {key};
          if (s_key.equals("process") || s_key.equals("process_file")) {
            const auto specs = split(value, ',');
            std::copy(specs.begin(), specs.end(),
                      std::back_inserter(s.process_specs));
          }
          else if (s_key.equals("n_max_quark_pairs"))
            s.n_max_quark_pairs = parse_int_with_suffix(value);
          else if (s_key.equals("batch_size"))
            s.batch_size = parse_int_with_suffix(value);
          else if (s_key.equals("n_batches"))
            s.mc_targets.n_min_batches = parse_int_with_suffix(value);
          else if (s_key.equals("n_events"))
            s.mc_targets.n_min_nonzero = parse_int_with_suffix(value);
          else if (s_key.equals("rel_stddev")) {
            bool ignore_stddev {false};
            if (!stob(value)) {
              ignore_stddev = true;
            }
            else {
              s.mc_targets.max_rel_stddev = std::stod(value);
              ignore_stddev = (s.mc_targets.max_rel_stddev == 0.0);
            }
            if (ignore_stddev)
              s.mc_targets.max_rel_stddev =
                  std::numeric_limits<double>::infinity();
          }
          else if (s_key.equals("independent_events"))
            s.independent_events_enabled = stob(value);
          else if (s_key.equals("n_batches_per_pool"))
            s.n_batches_per_pool = std::stol(value);
          else if (s_key.equals("event_pool_memory"))
            s.event_pool_memory = std::stol(value) * 1024 * 1024;
          else if (s_key.equals("verbosity"))
            s.msg_verbosity = Msg::to_verbosity(value);
          else if (s_key.equals("color", {"colour"}))
            s.msg_colourfulness = Msg::to_colourfulness(value);
          else if (s_key.equals("device_id", {"device"}))
            s.device_id_spec = value;
          else if (s_key.equals("seed"))
            s.seed_offset = parse_int_with_suffix(value);
          else if (s_key.equals("collision_energy")) {
            s.e_cms = std::stod(value);
            if (s.e_cms <= 0.0) {
              ERROR("The collision energy must be a positive number.");
              Mpi::exit_with_error();
            }
            s.cuts.e_cms = s.e_cms;
          }
          else if (s_key.equals("helicity_summing") ||
                   s_key.equals("helicity_sampling")) {
            if(stob(value) ^ (key == "helicity_sampling"))
              s.helicity_settings.treatment = Helicity_treatment::summed;
            else
              s.helicity_settings.treatment = Helicity_treatment::sampled;
          }
          else if (s_key.equals("helicity_integrator")) {
            // TODO: should probably move this to helicity settings
            s.phase_space.helicity_integrator_enabled = stob(value);
          }
          else if (s_key.equals("helicity_summing_options")) {
            s.helicity_settings.summing_options =
                to_helicity_summing_options(value);
          }
          else if (s_key.equals("fixed_helicities")) {
            // a falsy value such as "none" means to keep the default,
            // i.e. not to use a fixed helicity configuration
            if (stob(value)) {
              s.helicity_settings.fixed_helicities = value;
              s.helicity_settings.treatment = Helicity_treatment::fixed;
            }
          }
          else if (s_key.equals("mu2")) {
            s.scale2 = to_scale_setter_spec(value);
          }
          else if (s_key.equals("max_overweight_xs_contribution")) {
            s.max_eps = std::stod(value);
          }
          else if (s_key.equals("init_only")) {
            s.init_only = stob(value);
          }
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("main.gpu")) {
          if (key == "batch_size")
            s.gpu_batch_size = parse_int_with_suffix(value);
          else
            throw_unknown_setting_exception(
                section, key, {"batch_size"});
        }

        else if (section_key.equals("main.cpu")) {
          if (key == "batch_size")
            s.cpu_batch_size = parse_int_with_suffix(value);
          else
            throw_unknown_setting_exception(
                section, key, {"batch_size"});
        }

        else if (section_key.equals("events")) {
          Settings_key s_key {key};
          if (s_key.equals("output_disabled"))
            s.event_output_disabled = stob(value);
          else if (s_key.equals("lhef"))
            s.lhef_event_output_enabled = stob(value);
          else if (s_key.equals("input_path")) {
            // a falsy value such as "none" means to keep the default
            if (stob(value))
              s.event_input_path = value;
          }
          else if (s_key.equals("output_path")) {
            if (stob(value))
              s.event_output_path = value;
          }
          else if (s_key.equals("zero_weight_output_disabled"))
            s.zero_weight_event_output_enabled = !stob(value);
          else if (s_key.equals("unweighting_disabled"))
            s.unweighting_disabled = stob(value);
          else if (s_key.equals("particles_output_enabled"))
            s.particles_output_enabled = stob(value);
          else if (s_key.equals("leading_color_flow_output_enabled",
                                {"leading_colour_flow_output_enabled"}))
            s.leading_colour_flow_output_enabled = stob(value);
          else if (s_key.equals("random_numbers_output_enabled"))
            s.random_numbers_output_enabled = stob(value);
          else if (s_key.equals("cache_size")) {
            // a falsy value such as "none" means an unbounded cache
            s.event_cache_size =
                stob(value) ? parse_long_with_suffix(value) : 0;
            if (s.event_cache_size < 0) {
              ERROR("The event cache size must not be negative.");
              Mpi::exit_with_error();
            }
          }
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("model")) {
          const auto key_parts = split(key, '.');
          if (key_parts.size() == 2) {
            const std::string& ptcl_key {key_parts.front()};
            const Ptcl_num ptcl {particle_from_string(ptcl_key)};
            Settings_key s_key {key};
            if (s_key.equals(ptcl_key + ".active"))
              s.sm_params.active_particles[ptcl] = stob(value);
            else if (s_key.equals(ptcl_key + ".mass"))
              s.sm_params.masses[ptcl] = std::stod(value);
            else if (s_key.equals(ptcl_key + ".width"))
              s.sm_params.decay_widths[ptcl] = std::stod(value);
            else
              throw_unknown_setting_exception(
                  section, key, s_key.checked_main_keys());
          }
          if (key_parts.size() == 1) {
            Settings_key s_key {key};
            if (s_key.equals("ew_scheme"))
              s.sm_params.ew_scheme = to_electroweak_scheme(value);
            else if (s_key.equals("alpha_em"))
              s.sm_params.alpha_em = std::stod(value);
            else if (s_key.equals("sin2_theta_w"))
              s.sm_params.sin2_theta_w = std::stod(value);
            else if (s_key.equals("gf"))
              s.sm_params.GF = std::stod(value);
            else if (s_key.equals("fixed_alpha_s"))
              s.fixed_alpha_s = std::stod(value);
            else
              throw_unknown_setting_exception(
                  section, key, s_key.checked_main_keys());
          }
        }

        else if (section_key.equals("pdf")) {
          Settings_key s_key {key};
          if (s_key.equals("set")) {
            if (!stob(value))
              s.pdf_disabled = true;
            else
              s.pdfset = value;
          }
          else if (s_key.equals("member"))
            s.pdfmember = parse_int_with_suffix(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("cuts")) {
          Settings_key s_key {key};
          if (s_key.equals("jets.pt_min"))
            s.cuts.pT_min = std::stod(value);
          // Initially, `nu_max` had been introduced mistakenly
          // to denote the maximal rapidity.
          // We still accept it here to not break compatibility with old setups.
          else if (s_key.equals("jets.y_max", {"jets.nu_max"}))
            s.cuts.y_max = std::stod(value);
          else if (s_key.equals("jets.dR_min"))
            s.cuts.dR_min = std::stod(value);
          else if (s_key.equals("ll.m_min"))
            s.cuts.ll_m2_min = square(std::stod(value));
          else if (s_key.equals("ll.m_max"))
            s.cuts.ll_m2_max = square(std::stod(value));
          else if (s_key.equals("ll.pt_min"))
            s.cuts.ll_pT_min = std::stod(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("phase_space")) {
          Settings_key s_key {key};
          if (s_key.equals("integrator") || s_key.equals("points_file"))
            s.phase_space.generator = value;
          else if (s_key.equals("write_cached_results"))
            s.phase_space.write_cached_results = stob(value);
          else if (s_key.equals("cache_path"))
            s.phase_space.cache_path = value;
          else if (s_key.equals("use_cached_results"))
            s.phase_space.use_cached_results_if_possible = stob(value);
          else if (s_key.equals("integration_info_output_enabled"))
            s.phase_space.integration_info_output_enabled = stob(value);
          else if (s_key.equals("enhance_function"))
            s.phase_space.bias = value;
          else if (s_key.equals("optimizer", {"optimiser"}))
            s.phase_space.optimiser = value;
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("phase_space.vegas")) {
          Settings_key s_key {key};
          if (s_key.equals("n_bins"))
            s.phase_space.vegas.n_bins = parse_int_with_suffix(value);
          else if (s_key.equals("alpha"))
            s.phase_space.vegas.alpha = std::stod(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("phase_space.optimization",
                                    {"phase_space.optimisation"})) {
          Settings_key s_key {key};
          if (s_key.equals("n_iter"))
            s.phase_space.optimisation.n_iter = parse_int_with_suffix(value);
          else if (s_key.equals("n_nonzero_min_growth_factor"))
            s.phase_space.optimisation.n_nonzero_min_growth_factor =
                std::stod(value);
          else if (s_key.equals("n_nonzero_min"))
            s.phase_space.optimisation.n_nonzero_min = parse_int_with_suffix(value);
          else if (s_key.equals("convergence_threshold"))
            s.phase_space.optimisation.convergence_threshold =
                std::stod(value);
          else if (s_key.equals("n_converged_iter"))
            s.phase_space.optimisation.n_converged_iter =
                parse_int_with_suffix(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("phase_space.integration")) {
          Settings_key s_key {key};
          if (s_key.equals("n_iter"))
            s.phase_space.integration.n_iter = parse_int_with_suffix(value);
          else if (s_key.equals("n_nonzero_min_growth_factor"))
            s.phase_space.integration.n_nonzero_min_growth_factor =
                std::stod(value);
          else if (s_key.equals("n_nonzero_min"))
            s.phase_space.integration.n_nonzero_min = parse_int_with_suffix(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("dev")) {
          Settings_key s_key {key};
          if (s_key.equals("me2_only"))
            s.me2_only = stob(value);
          else if (s_key.equals("dummy_color_factors_allowed",
                                {"dummy_colour_factors_allowed"}))
            s.dummy_colour_factors_allowed = stob(value);
          else if (s_key.equals("dummy_averaging_factors_enabled"))
            s.dummy_averaging_factors_enabled = stob(value);
          else if (s_key.equals("dummy_symmetry_factors_enabled"))
            s.dummy_symmetry_factors_enabled = stob(value);
          else if (s_key.equals("deterministic_random_numbers_enabled"))
            s.deterministic_random_numbers_enabled = stob(value);
          // the former name of the setting above, from when it still
          // defaulted to being switched off
          else if (s_key.equals("deterministic_random_numbers_on_cuda_enabled"))
            s.deterministic_random_numbers_enabled = stob(value);
          else if (s_key.equals("diagnostics"))
            s.diagnostics = to_diagnostics(value);
          else if (s_key.equals("diagnostic_output_enabled"))
            s.diagnostics.enable_all();
          else if (s_key.equals("diagnostics_path",
                                {"diagnostic_path"}))
            s.diagnostics_path = value;
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else if (section_key.equals("nlo")) {
          Settings_key s_key {key};
          if (s_key.equals("enabled"))
            s.nlo.enabled = stob(value);
          else if (s_key.equals("mode")) {
            if (value != "full" && value != "born" && value != "vi" && value != "real")
              throw std::invalid_argument("Unknown [nlo] mode \"" + value + "\" (expected full|born|vi|real)");
            s.nlo.mode = value;
          } else if (s_key.equals("mu_r_factor"))
            s.nlo.mu_r_factor = std::stod(value);
          else if (s_key.equals("mu_f_factor"))
            s.nlo.mu_f_factor = std::stod(value);
          else
            throw_unknown_setting_exception(
                section, key, s_key.checked_main_keys());
        }

        else {
          throw_unknown_setting_section_exception(
              section, section_key.checked_main_keys());
        }
      }
    }

    std::stringstream error_epilog;
    if (s.process_specs.empty()) {
      error_epilog << "A process must either be specified using `"
                   << parser.prefixed_argument("--process")
                   << " <process>` or using the\n"
                   << "`process = <process>` setting in the `[main]` "
                   << "section of a runcard.";
    }
    else if (explicit_mc_target_required) {
      if (!ini_structure["main"].has("n_batches") &&
          !ini_structure["main"].has("n_events") &&
          !ini_structure["main"].has("rel_stddev")) {
        error_epilog << "An event generation target must be specified by using "
                        "at least\n"
                     << "one of the following options:\n"
                     << '\n'
                     << "- min. no. of batches: `"
                     << parser.prefixed_argument("--n-batches") << "`\n"
                     << "- min. no. of non-zero events: `"
                     << parser.prefixed_argument("--n-events") << "`\n"
                     << "- max. relative error target: `"
                     << parser.prefixed_argument("--rel-stddev") << "`\n"
                     << '\n'
                     << "Alternatively, you can specify them in the `[main]` "
                        "section of the runcards,\n"
                     << "using the `n_batches`, `n_events` or `rel_stddev` "
                        "settings, respectively.";
      }
    }

    if (error_epilog.rdbuf()->in_avail() != 0) {
      if (argprefix.empty()) {
        error_epilog << "\n\nDijet production example:\n\n"
                     << "    " << program_name
                     << " --process ppjj --n-batches 1000\n\n"
                     << "For a listing of options, use " << program_name
                     << " --help.";
      }
      // generate a dummy parser to print only the most basic usage
      Argument_parser dummy_parser {program_name, argprefix};
      dummy_parser.add_runcard_path_argument(Paths::default_runcard);
      std::stringstream desc;
      std::string current_type {argprefix.empty() ? "program" : "library"};
      desc << PROJECT_NAME
           << " is a portable " + current_type +
                  " that generates parton-level events\n"
                  "for a process at a high-energy physics collider such as "
                  "the LHC.";
      dummy_parser.add_description(desc.str());
      dummy_parser.add_epilog(error_epilog.str());
      std::cerr << dummy_parser;
      Mpi::exit_with_error();
    }
  }
  Mpi::exit_barrier();
  s.resolve_mpi_rank_dependent_settings();
  s.mpi_sync();
}

void Settings_reader::write_resolved_settings(const std::string& cache_dir,
                                              const std::string& temp_dir)
{
  // We use our copy of the runcard file stored in the cache,
  // where we should have read/write access,
  // which makes it safe to manipulate the file below.
  fs::path original_path {fs::path {Paths::temp_original_runcard}};

  // We might need a temporary location to make a copy of the original file,
  // before modifying it, such that we can restore it afterwards.
  // The reason is that mINI does not allow to change the path of an INIFile
  // instance, and it can also not be copied, so we can only modify in-place.
  fs::path tmp_path;

  // If there is no input file, we use a dummy input file instead.
  bool is_using_dummy_ini_file {!ini_file};
  if (is_using_dummy_ini_file) {
    original_path = temp_dir + "/dummy.ini";
    ini_file = std::make_shared<mINI::INIFile>(original_path);
  }
  else {
    // If we operate on a non-dummy file, we want to preserve it
    // by making a temporary copy of the original file.
    tmp_path = temp_dir;
    tmp_path /= original_path.filename();
    fs::copy(original_path, tmp_path, fs::copy_options::update_existing);
  }

  // Write the resolved settings.
  ini_file->write(ini_structure, true);

  // Move the updated file to storage.
  // Note that mINI does not seem to write a final newline,
  // so we write it manually.
  fs::path storage_path {fs::path {cache_dir}};
  storage_path /= "resolved.ini";
  fs::copy(original_path, storage_path, fs::copy_options::update_existing);
  std::ofstream file {storage_path, std::ios_base::app};
  file << '\n';
  file.close();

  if (is_using_dummy_ini_file)
    // If we operated on a dummy file, we delete the mINI instance pointing to it.
    ini_file.reset();
  else
    // If we operated on a non-dummy file, we restore the original file.
    fs::copy(tmp_path, original_path, fs::copy_options::update_existing);
}

void Settings_reader::write_resolved_settings()
{
  write_resolved_settings(Paths::process_cache, Paths::process_temp);
}

void Settings_reader::write_resolved_settings_with_process_override(
    const std::string& cache_dir, const std::string& temp_dir,
    const std::vector<std::string>& process_specs,
    const std::vector<Setting_override>& overrides)
{
  // Remember the previous state of every entry we patch, so that it can be
  // restored below. The reader is shared across all Processes an API user
  // constructs, and each of them writes its own resolved runcard, so a patch
  // must not leak into the next one.
  struct Saved_entry {
    std::string section;
    std::string key;
    std::string value;
    bool was_present;
  };
  std::vector<Saved_entry> saved;
  saved.reserve(overrides.size() + 1);
  // Passing a null `value` removes the entry instead of setting it.
  auto patch = [&](const std::string& section, const std::string& key,
                   const std::string* value) {
    const bool was_present {ini_structure[section].has(key)};
    saved.push_back({section, key,
                     was_present ? ini_structure[section][key] : std::string {},
                     was_present});
    if (value == nullptr)
      ini_structure[section].remove(key);
    else
      ini_structure[section][key] = *value;
  };

  if (process_specs.empty()) {
    patch("main", "process", nullptr);
  }
  else {
    const std::string joined {join(process_specs, ",")};
    patch("main", "process", &joined);
  }
  for (const auto& override_entry : overrides)
    patch(override_entry.section, override_entry.key,
          &override_entry.value);

  write_resolved_settings(cache_dir, temp_dir);

  for (const auto& entry : saved) {
    if (entry.was_present)
      ini_structure[entry.section][entry.key] = entry.value;
    else
      ini_structure[entry.section].remove(entry.key);
  }
}

void Settings_reader::set(const std::string& section, const std::string& key,
                          const std::string& value)
{
  ini_structure[section][key] = value;
}

void Settings_reader::set(const std::string& section, const std::string& key,
                          double value)
{
  std::ostringstream oss;
  oss << value;
  ini_structure[section][key] = oss.str();
}

void Settings_reader::add_settings_from_args(const Argument_parser& parser)
{
  if (parser.is_used("--settings")) {
    for (const auto& settings_arg :
         parser.get<std::vector<std::string>>("--settings")) {
      const auto settings = split(settings_arg, ',');
      for (const auto& setting : settings) {
        const auto key_value {split(setting, '=')};
        std::string section, key;
        // Optionally, we allow to use the colon ':' as an unambiguous way
        // to separate the section and the key.
        const auto section_and_key {split(key_value[0], ':')};
        if (section_and_key.size() > 2) {
          throw std::invalid_argument(
              "Only one colon ':' is allowed to separate the section "
              "and the key in a --settings argument. "
              "E.g., `--settings section:key=value");
        }
        if (section_and_key.size() == 2) {
          section = section_and_key[0];
          key = section_and_key[1];
        }
        else {
          // No colon ':' was used, so let's assume that the last dot '.'
          // separates the section and the key.
          const auto key_parts {split(key_value[0], '.')};
          for (size_t i {0}; i < key_parts.size() - 1; ++i) {
            section += key_parts[i] + ".";
          }
          if (!section.empty())
            section = section.substr(0, section.size() - 1);
          else
            section = "main";
          key = key_parts.back();
        }
        ini_structure[section][key] = key_value[1];
      }
    }
  }
}
