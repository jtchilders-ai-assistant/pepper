// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "settings.h"

#include "pepper/config.h"

#include "argument_parser.h"
#include "mpi.h"
#include "paths.h"
#include "system.h"
#include "utilities.h"
#include <cassert>
#include <filesystem>
#include <iostream>
#include <mini/ini.h>
#include <string>

namespace fs = std::filesystem;

using namespace Pepper;

void print_help_and_exit_with_error(const Argument_parser& parser)
{
  assert(Mpi::is_main_rank());
  std::cerr << parser;
  Mpi::exit_with_error();
}

bool stob(const std::string& s)
{
  if (case_insensitive_equal(s, "false") || case_insensitive_equal(s, "no") ||
      case_insensitive_equal(s, "none") || s == "0") {
    return false;
  }
  return true;
}

Settings::Settings()
{
  data_path = fs::path {PEPPER_INSTALL_DATADIR} / "pepper_data";
  if (!fs::exists(fs::path {PEPPER_INSTALL_DATADIR} / "pepper_data")) {
    data_path = fs::path {PEPPER_BUILD_DATADIR};
  }
  data_path = get_environment_variable("PEPPER_DATA_PATH", data_path);
  device_id_spec = get_environment_variable("PEPPER_DEVICE_ID", "-1");
}

void Settings::read(int argc, char** argv, const std::string& argprefix)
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
    const std::string program_name {fs::path(argv[0]).filename()};
    Argument_parser parser(program_name, argprefix);
    parser.set_exit_handler([] { Mpi::exit_with_success(); });

    parser.add_runcard_path_argument(Paths::default_runcard);

    // declare main options
    parser.add_argument("-p", "--process")
        .help("select process");
    parser.add_argument("-b", "--batch-size")
        .help("set event batch size");
    parser.add_argument("-n", "--n-batches")
        .help("set number of event batches");
    parser.add_argument("-q", "--quiet")
        .help("use minimum output verbosity")
        .implicit_value(true);
    parser.add_argument("-V", "--verbose")
        .help("use high output verbosity")
        .implicit_value(true);
    parser.add_argument("-d", "--debug")
        .help("use maximum output verbosity")
        .implicit_value(true);
    parser.add_argument("--no-color")
        .help("never use colored output")
        .implicit_value(true);
    parser.add_argument("--color")
        .help("always use colored output")
        .implicit_value(true);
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
    parser.add_argument("--leading-colour-flow-output-disabled")
        .help("disable leading colour flow output")
        .implicit_value(true);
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
    parser.add_argument("--me2-only")
        .help("integrate over |ME|^2 only")
        .implicit_value(true);
    parser.add_argument("--dummy-color-factors-allowed")
        .help("set colour factors to `1' if no colour factor file is found");
    parser.add_argument("--dummy-averaging-factors-enabled")
        .help("set initial state averaging factors to `1'");
    parser.add_argument("--dummy-symmetry-factors-enabled")
        .help("set initial and final state symmetry factors to `1'");
    parser.add_argument("--fixed-helicities")
        .help("select a fixed helicity configuration");

    parser.add_argument("--settings")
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
    ini_path = parser.runcard_path();
    if (ini_path == "-")
      ini_path = "";

    // load runcard data from stdin, if available
    _did_read_from_stdin = stdin_has_data();
    if (_did_read_from_stdin) {
      if (!ini_path.empty() && parser.runcard_path_is_used()) {
        ERROR("It is not possible to provide runcard data via standard input"
              " (e.g. through a UNIX pipe), and to specify a runcard file"
              " (here: `", ini_path, "', at the same time.");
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
      ini_path = tmp_path;
    }

    // open runcard file
    if (ini_path != "") {
      if (fs::exists(ini_path)) {
        ini_file = std::make_shared<mINI::INIFile>(ini_path);
      }
      else if (parser.runcard_path_is_used()) {
        ERROR("There is no file at the given runcard path `", ini_path, "'.");
        Mpi::exit_with_error();
      }
      else {
        ini_path = "";
      }
    }

    // load runcard settings
    if (ini_file)
      ini_file->read(ini_structure);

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
    if (parser.is_used("--no-color")) {
      n_colour_flags++;
      ini_structure["main"]["color"] = "never";
    }
    if (parser.is_used("--color")) {
      n_colour_flags++;
      ini_structure["main"]["color"] = "always";
    }
    if (n_colour_flags > 1) {
      ERROR("Only one of --color or --no-color may be used.");
      print_help_and_exit_with_error(parser);
    }
    if (auto fn = parser.present("--device-id")) {
      ini_structure["main"]["device_id_spec"] = *fn;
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
      ini_structure["dev"]["fixed_helicities"] = *fn;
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
    if (parser.is_used("--leading-colour-flow-output-disabled")) {
      ini_structure["events"]["leading_colour_flow_output_enabled"] = "false";
    }
    if (parser.is_used("--random-number-output-enabled")) {
      ini_structure["events"]["random_numbers_output_enabled"] = "true";
    }

    // write phase space options to ini structure
    if (auto fn = parser.present("--psi")) {
      ini_structure["phase_space"]["integrator"] = *fn;
    };

    // write dev options to ini structure
    if (parser.is_used("--diagnostic-output-enabled")) {
      ini_structure["dev"]["diagnostic_output_enabled"] = "true";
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

    // add settings provided by the user via the --settings switch
    if (auto fn = parser.present("--settings")) {
      const auto settings = split(*fn, ',');
      for (const auto& setting : settings) {
        const auto key_value {split(setting, '=')};
        const auto key_parts {split(key_value[0], '.')};
        std::string section;
        for (size_t i {0}; i < key_parts.size() - 1; ++i) {
          section += key_parts[i] + ".";
        }
        if (!section.empty())
          section = section.substr(0, section.size() - 1);
        else
          section = "main";
        ini_structure[section][key_parts.back()] = key_value[1];
      }
    }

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
      //println("[", section, "]");

      for (auto const& [key, value] : ini_structure[section]) {
      // println(key, " = ", value);

        if (section == "main") {
          if (key == "process" || key == "process_file") {
            const auto specs = split(value, ',');
            std::copy(specs.begin(), specs.end(),
                      std::back_inserter(process_specs));
          }
          else if (key == "n_max_quark_pairs")
            n_max_quark_pairs = std::stoi(value);
          else if (key == "batch_size")
            batch_size = std::stoi(value);
          else if (key == "n_batches")
            n_batches = std::stoi(value);
          else if (key == "verbosity")
            msg_verbosity = Msg::to_verbosity(value);
          else if (key == "color")
            msg_colourfulness = Msg::to_colourfulness(value);
          else if (key == "device_id" || key == "device")
            device_id_spec = value;
          else if (key == "seed")
            seed_offset = std::stoi(value);
          else if (key == "collision_energy") {
            e_cms = std::stod(value);
            if (e_cms <= 0.0) {
              ERROR("The collision energy must be a positive number.");
              Mpi::exit_with_error();
            }
            cuts.e_cms = e_cms;
          }
          else if (key == "helicity_summing" || key == "helicity_sampling") {
            if(stob(value) ^ (key == "helicity_sampling"))
              helicity_settings.treatment = Helicity_treatment::summed;
            else
              helicity_settings.treatment = Helicity_treatment::sampled;
          }
          else if (key == "helicity_integrator") {
            // TODO: should probably move this to helicity settings
            phase_space.helicity_integrator_enabled = stob(value);
          }
          else if (key == "helicity_summing_options") {
            helicity_settings.summing_options =
                to_helicity_summing_options(value);
          }
          else if (key == "fixed_helicities" && stob(value)) {
            helicity_settings.fixed_helicities = value;
            helicity_settings.treatment = Helicity_treatment::fixed;
          }
          else if (key == "mu2") {
            scale2_spec = value;
          }
          else if (key == "fixed_alpha_s") {
            fixed_alpha_s = std::stod(value);
          }
          else if (key == "max_overweight_xs_contribution") {
            max_eps = std::stod(value);
          }
        }

        else if (section == "main.gpu") {
          if (key == "batch_size")
            gpu_batch_size = std::stoi(value);
        }

        else if (section == "main.cpu") {
          if (key == "batch_size")
            cpu_batch_size = std::stoi(value);
        }

        else if (section == "events") {
          if (key == "output_disabled")
            event_output_disabled = stob(value);
          else if (key == "lhef")
            lhef_event_output_enabled = stob(value);
          else if (key == "input_path" && stob(value))
            event_input_path = value;
          else if (key == "output_path" && stob(value))
            event_output_path = value;
          else if (key == "zero_weight_output_disabled")
            zero_weight_event_output_enabled = !stob(value);
          else if (key == "unweighting_disabled")
            unweighting_disabled = stob(value);
          else if (key == "particles_output_enabled")
            particles_output_enabled = stob(value);
          else if (key == "leading_colour_flow_output_enabled")
            leading_colour_flow_output_enabled = stob(value);
          else if (key == "random_numbers_output_enabled")
            random_numbers_output_enabled = stob(value);
        }

        else if (section == "pdf") {
          if (key == "set") {
            if (!stob(value))
              pdf_disabled = true;
            else
              pdfset = value;
          }
          if (key == "member")
            pdfmember = std::stoi(value);
        }

        else if (section == "cuts") {
          if (key == "jets.pt_min" || key == "jets.pT_min")
            cuts.pT_min = std::stod(value);
          else if (key == "jets.nu_max")
            cuts.nu_max = std::stod(value);
          else if (key == "jets.dR_min" || key == "jets.dr_min")
            cuts.dR_min = std::stod(value);
          else if (key == "ll.m_min")
            cuts.ll_m2_min = square(std::stod(value));
          else if (key == "ll.m_max")
            cuts.ll_m2_max = square(std::stod(value));
        }

        else if (section == "phase_space") {
          if (key == "integrator" || key == "points_file")
            phase_space.generator = value;
          else if (key == "write_cached_results")
            phase_space.write_cached_results = stob(value);
          else if (key == "cache_path")
            phase_space.cache_path = value;
          else if (key == "use_cached_results")
            phase_space.use_cached_results_if_possible = stob(value);
          else if (key == "integration_info_output_enabled")
            phase_space.integration_info_output_enabled = stob(value);
          else if (key == "enhance_function")
            phase_space.bias = value;
        }

        else if (section == "phase_space.chili") {
          if (key == "n_s_channels")
            phase_space.chili.n_s_channels = std::stoi(value);
          else if (key == "beta")
            phase_space.chili.beta = std::stod(value);
        }

        else if (section == "phase_space.vegas") {
          if (key == "disabled")
            phase_space.vegas.disabled = stob(value);
          else if (key == "n_bins_start")
            phase_space.vegas.n_bins_start = std::stoi(value);
          else if (key == "n_bins_max")
            phase_space.vegas.n_bins_max = std::stoi(value);
          else if (key == "alpha")
            phase_space.vegas.alpha = std::stod(value);
        }

        else if (section == "phase_space.optimisation") {
          if (key == "n_iter")
            phase_space.optimisation.n_iter = std::stoi(value);
          else if (key == "n_nonzero_min_growth_factor")
            phase_space.optimisation.n_nonzero_min_growth_factor =
                std::stod(value);
          else if (key == "n_nonzero_min")
            phase_space.optimisation.n_nonzero_min = std::stoi(value);
        }

        else if (section == "phase_space.integration") {
          if (key == "n_iter")
            phase_space.integration.n_iter = std::stoi(value);
          else if (key == "n_nonzero_min_growth_factor")
            phase_space.integration.n_nonzero_min_growth_factor =
                std::stod(value);
          else if (key == "n_nonzero_min")
            phase_space.integration.n_nonzero_min = std::stoi(value);
        }

        else if (section == "dev") {
          if (key == "me2_only")
            me2_only = stob(value);
          else if (key == "dummy_color_factors_allowed")
            dummy_colour_factors_allowed = stob(value);
          else if (key == "dummy_averaging_factors_enabled")
            dummy_averaging_factors_enabled = stob(value);
          else if (key == "dummy_symmetry_factors_enabled")
            dummy_symmetry_factors_enabled = stob(value);
          else if (key == "deterministic_random_numbers_on_cuda_enabled")
            deterministic_random_numbers_on_cuda_enabled = stob(value);
          else if (key == "diagnostic_output_enabled")
            diagnostic_output_enabled = stob(value);
          else if (key == "diagnostic_path")
            diagnostic_path = value;
        }
      }
    }

    if (process_specs.empty()) {
      std::stringstream epilog;
      epilog << "A process must either be specified using `"
             << parser.prefixed_argument("--process")
             << " <process>` or using the\n"
             << "`process = <process>` setting in the `[main]` "
             << "section of a runcard.";
      if (argprefix.empty()) {
        epilog << "\n\nDijet production example:\n\n"
               << "    " << program_name << " -p ppjj\n\n"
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
      dummy_parser.add_epilog(epilog.str());
      std::cerr << dummy_parser;
      Mpi::exit_with_error();
    }
  }
  Mpi::exit_barrier();
  mpi_sync();
  resolve_mpi_rank_dependent_settings();
}

void Settings::write_resolved_settings()
{
  // write ini file with all resolved settings (i.e. with overrides from the cmd
  // line applied)
  if (ini_file) {
    fs::path ini_filename {ini_path.filename()};

    fs::path tmp_path {fs::path{Paths::process_diagnostics}};
    tmp_path /= ini_filename;
    tmp_path += ".original";

    fs::path storage_path {fs::path{Paths::process_diagnostics}};
    storage_path /= "resolved.ini";

    fs::copy(ini_path, tmp_path, fs::copy_options::update_existing);

    ini_file->write(ini_structure, true);

    // mINI does not seem to write a final newline, rectify this
    std::ofstream file {ini_path, std::ios_base::app};
    file << '\n';
    file.close();

    fs::rename(ini_path, storage_path);
    fs::rename(tmp_path, ini_path);
  }
}

void Settings::resolve_device_specific_settings()
{
  if (Kokkos::device_id() == -1)
  {
    if (cpu_batch_size != -1)
      batch_size = cpu_batch_size;
  }
  else
  {
    if (gpu_batch_size != -1)
      batch_size = gpu_batch_size;
  }
}

void Settings::mpi_sync()
{
  Mpi::cast_serializable(*this);
}

void Settings::resolve_mpi_rank_dependent_settings()
{
  // evaluate device_id_spec to determine device_id,
  // which, depending on the format given by the user,
  // can depend on the MPI rank
  std::vector<std::string> components {split(device_id_spec, ':')};
  switch (components.size()) {
  case 1:
    // the user wants to use the default behaviour ("-1") or an explicit
    // constant device ID (any non-negative integer)
    device_id = std::stoi(components[0]);
    break;
  case 2:
  case 3:
    const int increment {components.size() == 3 ? std::stoi(components[2]) : 1};
    device_id = std::stoi(components[0]) +
                (Mpi::rank() * increment) % std::stoi(components[1]);
    break;
  }
}
