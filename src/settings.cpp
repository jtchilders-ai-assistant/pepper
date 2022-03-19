#include "settings.h"
#include "system.h"
#include <cassert>
#include <getopt.h>
#include <iostream>
#include <string>

void Settings::read(int argc, char** argv)
{
  // Disable getopt.h error reporting, we do it ourselves.
  // Parse cmdline options, adapted from
  // https://www.informit.com/articles/article.aspx?p=175771&seqNum=3
  struct option longopts[] = {{"process", required_argument, NULL, 'p'},
                              {"batch-size", required_argument, NULL, 'b'},
                              {"n-batches", required_argument, NULL, 'n'},
                              {0, 0, 0, 0}};
  int getopt_err = 0;
  int c;
  while ((c = getopt_long(argc, argv, ":p:b:n:", longopts, NULL)) != -1) {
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
  if (getopt_err)
    print_short_help_and_exit(argc, argv);

  // parse environment variables
  data_path = get_environment_variable("BG2_DATA_PATH", data_path);
}

int Settings::print_short_help_and_exit(int argc, char** argv)
{
  (void)argc;
  assert(argc > 0);
  std::cout << "Usage: " << argv[0]
            << " -p <process_string> -b <batch_size> -n <n_batches>\n";
  exit(1);
}
