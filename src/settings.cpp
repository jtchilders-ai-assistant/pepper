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
      {"helicity-mode", required_argument, NULL, 'H'},
      {"fixed-helicities", required_argument, NULL, 'F'},
      {"me2-only", no_argument, NULL, 'm'},
      {0, 0, 0, 0}};
  int getopt_err = 0;
  char c;
  while ((c = getopt_long(argc, argv, ":p:b:n:H:P:m", longopts, NULL)) != -1) {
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
    case 'H':
      try {
        helicity_mode = to_helicity_mode(optarg);
      }
      catch (std::invalid_argument& e) {
        println("ERROR when parsing value for option `-", c, "': ", e.what());
        getopt_err = 1;
      }
      break;
    case 'P':
      fixed_helicities = optarg;
      helicity_mode = Helicity_mode::fixed;
      break;
    case 'm':
      me2_only = true;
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
  if (fixed_helicities != "") {
    println("WARNING: The `--fixed-helicities|-F' is a debugging feature.\n",
            "Its ordering is not related to the ordering of the particles in\n"
            "the process definition, but to the so-called base dyck ordering.");
    if (helicity_mode != Helicity_mode::fixed) {
      println("ERROR: The `--fixed-helicities|-F' can not be used with "
              "`--helicity-mode|-H '",
              to_string(helicity_mode), '.');
      getopt_err = 1;
    }
  }
  if (getopt_err)
    print_short_help_and_exit(argc, argv);
}

int Settings::print_short_help_and_exit(int argc, char** argv)
{
  (void)argc;
  assert(argc > 0);
  println("Usage: ", argv[0], " [-p <process_string>]", " [-b <batch_size>]",
          " [-n <n_batches>]", " [-H sample|sum|cache]", '\n');
  exit(1);
}
