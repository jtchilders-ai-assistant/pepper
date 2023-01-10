#include "settings.h"
#include "print.h"
#include "system.h"
#include <argparse/argparse.hpp>
#include <cassert>
#include <iostream>
#include <string>

void print_help_and_exit_with_error(const argparse::ArgumentParser& parser)
{
  std::cerr << parser;
  std::exit(1);
}

Settings::Settings()
{
  data_path = get_environment_variable("BG2_DATA_PATH", data_path);
}

void Settings::read(int argc, char** argv)
{
  argparse::ArgumentParser parser(PROJECT_NAME, PROJECT_VERSION);

  // physics
  parser.add_argument("-p", "--process")
      .help("selects process")
      .default_value(process);
  parser.add_argument("-F", "--fixed-helicities")
      .help("selects a fixed helicity")
      .default_value(helicity_settings.fixed_helicities);
  parser.add_argument("-m", "--me2-only")
      .help("enables integration over |ME|^2 only")
      .default_value(me2_only)
      .implicit_value(true);

  // debugging
  parser.add_argument("-M", "--dummy-color-factors-allowed")
      .help("sets colour factors to `1' when no colour factor file is found")
      .default_value(dummy_colour_factors_allowed)
      .implicit_value(true);
  parser.add_argument("-d", "--debug")
      .help("selects maximum output velocity")
      .default_value(msg_verbosity >= Msg::Verbosity::debug)
      .implicit_value(true);
  parser.add_argument("-g", "--diagnostic-output-enabled")
      .help("enables diagnostic output")
      .default_value(diagnostic_output_enabled)
      .implicit_value(true);

  // Monte Carlo arguments
  parser.add_argument("-b", "--batch-size")
      .help("sets event batch size")
      .default_value(batch_size)
      .scan<'d', int>();
  parser.add_argument("-n", "--n-batches")
      .help("sets number of event batches")
      .default_value(n_batches)
      .scan<'d', int>();
  parser.add_argument("-S", "--helicity-summing")
      .help("enables helicity summing")
      .default_value(helicity_settings.treatment == Helicity_treatment::summed);
  parser.add_argument("-w", "--unweighting-disabled")
      .help("disables event unweighting")
      .default_value(unweighting_disabled)
      .implicit_value(true);

  // steering program output
  parser.add_argument("-q", "--quiet")
      .help("selects low output verbosity")
      .default_value(msg_verbosity >= Msg::Verbosity::warn)
      .implicit_value(true);
  parser.add_argument("-V", "--verbose")
      .help("selects high output verbosity")
      .default_value(msg_verbosity >= Msg::Verbosity::verbose)
      .implicit_value(true);
  parser.add_argument("-c", "--no-color")
      .help("never use colored output")
      .default_value(msg_colourfulness == Msg::Colourfulness::never)
      .implicit_value(true);
  parser.add_argument("-C", "--color")
      .help("always use colored output")
      .default_value(msg_colourfulness == Msg::Colourfulness::always)
      .implicit_value(true);
  parser.add_argument("-o", "--output")
      .help("selects event output path")
      .default_value(event_output_path);
  parser.add_argument("-Q", "--output-disabled")
      .help("disables event output")
      .default_value(event_output_disabled)
      .implicit_value(true);
  parser.add_argument("-z", "--zero-weight-output-disabled")
      .help("disables zero-weight event output")
      .default_value(!zero_weight_event_output_enabled)
      .implicit_value(true);

  // GPU options
  parser.add_argument("-D", "--device")
      .help("selects GPU device ID")
      .default_value(device_id)
      .scan<'d', int>();

  try {
    parser.parse_args(argc, argv);
  }
  catch (const std::runtime_error& err) {
    ERROR(err.what());
    print_help_and_exit_with_error(parser);
    std::cerr << parser;
    std::exit(1);
  }

  process = parser.get<std::string>("--process");
  batch_size = parser.get<int>("--batch-size");
  n_batches = parser.get<int>("--n-batches");
  me2_only = parser.get<bool>("--me2-only");
  dummy_colour_factors_allowed =
      parser.get<bool>("--dummy-color-factors-allowed");
  device_id = parser.get<int>("--device");
  event_output_path = parser.get<std::string>("--output");
  event_output_disabled = parser.get<bool>("--output-disabled");
  zero_weight_event_output_enabled =
      !parser.get<bool>("--zero-weight-output-disabled");
  unweighting_disabled =
      parser.get<bool>("--unweighting-disabled");
  diagnostic_output_enabled =
      parser.get<bool>("--diagnostic-output-enabled");

  if (parser.is_used("--helicity-summing")) {
    helicity_settings.treatment = Helicity_treatment::summed;
    auto optarg {parser.get<std::string>("--helicity-summing")};
    if (optarg != "") {
      try {
        helicity_settings.summing_options = to_helicity_summing_options(optarg);
      }
      catch (std::invalid_argument& e) {
        ERROR("While parsing value for option `-S|--helicity-summing': ", e.what());
        print_help_and_exit_with_error(parser);
      }
    }
  }
  if (parser.is_used("--fixed-helicities")) {
    helicity_settings.fixed_helicities = parser.get<std::string>("--fixed-helicities");
    if (helicity_settings.fixed_helicities != "") {
      WARN("`-F|--fixed-helicities' is a debugging option.\n",
           "Its ordering is not related to the ordering of the particles in\n"
           "the process definition, but to the so-called base dyck ordering.");
    }
    helicity_settings.treatment = Helicity_treatment::fixed;
  }

  int n_verbosity_flags {0};
  if (parser.is_used("--quiet")) {
    msg_verbosity = Msg::Verbosity::warn;
    n_verbosity_flags++;
  }
  if (parser.is_used("--debug")) {
    msg_verbosity = Msg::Verbosity::debug;
    n_verbosity_flags++;
  }
  if (parser.is_used("--verbose")) {
    msg_verbosity = Msg::Verbosity::verbose;
    n_verbosity_flags++;
  }
  if (n_verbosity_flags > 1) {
    ERROR("Only one of --quiet|-q, --verbose|-v, or --debug|-d may be used.");
    print_help_and_exit_with_error(parser);
  }

  int n_colour_flags {0};
  if (parser.is_used("--no-color")) {
      msg_colourfulness = Msg::Colourfulness::never;
      n_colour_flags++;
  }
  if (parser.is_used("--color")) {
      msg_colourfulness = Msg::Colourfulness::always;
      n_colour_flags++;
  }
  if (n_colour_flags > 1) {
    ERROR("Only one of --color|-C or --no-color|-c may be used.");
    print_help_and_exit_with_error(parser);
  }
}
