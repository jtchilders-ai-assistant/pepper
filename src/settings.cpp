#include "settings.h"
#include "print.h"
#include "system.h"
#include <cassert>
#include <getopt.h>
#include <iostream>
#include <string>

Settings::Settings()
{
  data_path = get_environment_variable("BG2_DATA_PATH", data_path);
}

void Settings::read(int argc, char** argv)
{
  // Disable getopt.h error reporting, we do it ourselves.
  // Parse cmdline options, adapted from
  // https://www.informit.com/articles/article.aspx?p=175771&seqNum=3
  struct option longopts[] = {
      {"process", required_argument, NULL, 'p'},
      {"batch-size", required_argument, NULL, 'b'},
      {"n-batches", required_argument, NULL, 'n'},
      {"helicity-summing", optional_argument, NULL, 'S'},
      {"fixed-helicities", required_argument, NULL, 'F'},
      {"me2-only", no_argument, NULL, 'm'},
      {"dummy-colour-factors-allowed", no_argument, NULL, 'M'},
      {"device", required_argument, NULL, 'D'},
      {"output", required_argument, NULL, 'o'},
      {"output-disabled", no_argument, NULL, 'Q'},
      {"zero-weight-event-output-enabled", no_argument, NULL, 'z'},
      {"unweighting-disabled", no_argument, NULL, 'w'},
      {"diagnostic-output-enabled", no_argument, NULL, 'g'},
      {"no-color", no_argument, NULL, 'c'},
      {"color", no_argument, NULL, 'C'},
      {"quiet", no_argument, NULL, 'q'},
      {"verbose", no_argument, NULL, 'v'},
      {"debug", no_argument, NULL, 'd'},
      {0, 0, 0, 0}};
  int getopt_err = 0;
  char c;
  int n_verbosity_flags {0};
  int n_colourfulness_flags {0};
  while ((c = getopt_long(argc, argv, ":p:b:n:S::F:D:o:QzwgmMcCqvd", longopts, NULL)) != -1) {
    switch (c) {
    case 'p':
      process = optarg;
      break;
    case 'b':
      batch_size = atoi(optarg);
      break;
    case 'n':
      n_batches = atoi(optarg);
      break;
    case 'S':
      helicity_settings.treatment = Helicity_treatment::summed;
      if (optarg) {
        try {
          helicity_settings.summing_options = to_helicity_summing_options(optarg);
        }
        catch (std::invalid_argument& e) {
          println("ERROR when parsing value for option `-", c, "': ", e.what());
          getopt_err = 1;
        }
      }
      break;
    case 'F':
      helicity_settings.treatment = Helicity_treatment::fixed;
      helicity_settings.fixed_helicities = optarg;
      break;
    case 'm':
      me2_only = true;
      break;
    case 'M':
      dummy_colour_factors_allowed = true;
      break;
    case 'D':
      device_id = atoi(optarg);
      break;
    case 'o':
      event_output_path = optarg;
      break;
    case 'Q':
      event_output_disabled = true;
      break;
    case 'z':
      zero_weight_event_output_enabled = true;
      break;
    case 'w':
      unweighting_disabled = true;
      break;
    case 'g':
      diagnostic_output_enabled = true;
      break;
    case 'c':
      n_colourfulness_flags++;
      msg_colourfulness = Msg::Colourfulness::never;
      break;
    case 'C':
      n_colourfulness_flags++;
      msg_colourfulness = Msg::Colourfulness::always;
      break;
    case 'q':
      n_verbosity_flags++;
      msg_verbosity = Msg::Verbosity::warn;
      break;
    case 'v':
      n_verbosity_flags++;
      msg_verbosity = Msg::Verbosity::verbose;
      break;
    case 'd':
      n_verbosity_flags++;
      msg_verbosity = Msg::Verbosity::debug;
      break;
    case ':': /* missing option argument */
      fprintf(stderr, "ERROR: option `-%c' requires an argument.\n", optopt);
      getopt_err = 1;
      break;
    case '?':
      // We do not accept an ambiguous match or an extraneous parameter.
      fprintf(stderr, "ERROR: Option `%s' is ambiguous or invalid.\n",
              argv[optind - 1]);
      getopt_err = 1;
      break;
    default: /* invalid option */
      fprintf(stderr, "ERROR: Option `-%c' is invalid.\n", optopt);
      getopt_err = 1;
      break;
    }
  }
  if (helicity_settings.fixed_helicities != "") {
    println("WARNING: The `--fixed-helicities|-F' is a debugging feature.\n",
            "Its ordering is not related to the ordering of the particles in\n"
            "the process definition, but to the so-called base dyck ordering.");
    if (helicity_settings.treatment != Helicity_treatment::fixed) {
      println("ERROR: The `--fixed-helicities|-F' can not be used with "
              "`--helicity-mode|-H '",
              to_string(helicity_settings.treatment), '.');
      getopt_err = 1;
    }
  }
  if (n_verbosity_flags > 1) {
    println("ERROR: Only one of --quiet|-q, --verbose|-v, or --debug|-d may be "
            "used.");
    getopt_err = 1;
  }
  if (n_colourfulness_flags > 1) {
    println("ERROR: Only one of --color|-C or --no-color|-c may be used.");
    getopt_err = 1;
  }
  if (getopt_err)
    print_short_help_and_exit(argc, argv);
}

int Settings::print_short_help_and_exit(int argc, char** argv)
{
  (void)argc;
  assert(argc > 0);
  println("Usage: ", argv[0],
          " [-p <process_string>]",
          " [-b <batch_size>]",
          " [-n <n_batches>]",
          " [-S[c][p]]",
          " [--no-colour]",
          " [-o|--output <event_output_file>]",
          " [-Q|--output-disabled]",
          " [-z|--zero-weight-event-output-enabled]",
          " [-w|--unweighting-disabled]",
          " [-g|--diagnostic-output-enabled]",
          " [-q|--quiet]",
          " [-v|--verbose]",
          " [-d|--debug]",
          '\n');
  exit(1);
}
