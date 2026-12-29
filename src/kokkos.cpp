// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "kokkos.h"
#include "settings.h"
#include "system.h"
#include <iostream>
#include <cstdlib>
#include <cstring>

#ifdef PEPPER_SYCL_ONLY
namespace Pepper_kokkos {
void initialise_and_register_finalise(const Settings&, int&, char*[]) {}
void print_configuration(std::ostream& os) { os << "Pepper configuration:\n -> SYCL-only build (standalone queue)\n"; }
int device_id() { return -1; }
} // namespace Pepper_kokkos
#else
#include "Kokkos_Core.hpp"

namespace Pepper_kokkos {

void initialise_and_register_finalise(const Settings& s, int& argc, char* argv[])
{
  // determine the device ID selected by the user
  // and make it available to Kokkos
  if (s.device_id != -1) {
    set_environment_variable("KOKKOS_DEVICE_ID", std::to_string(s.device_id));
  }
  // determine if --kokkos-help is available,
  // as we should exit after Kokkos displays its help
  bool kokkos_help_requested {false};
  for (int i {0}; i < argc; ++i) {
    if (strcmp(argv[i], "--kokkos-help") == 0) {
      kokkos_help_requested = true;
      break;
    }
  }
  // initialize and register finalization
  Kokkos::initialize(argc, argv);
  std::atexit(Kokkos::finalize);
  // exit if the --kokkos-help argument was given
  if (kokkos_help_requested) {
    std::cerr << "Will exit after displaying Kokkos' help. Use `--help` to "
                 "display Pepper's help.\n";
    std::exit(0);
  }
}

void print_configuration(std::ostream& os)
{
  os << "Pepper configuration:\n";
  std::stringstream kokkos_config_stream;
  Kokkos::DefaultExecutionSpace {}.print_configuration(kokkos_config_stream);
  kokkos_config_stream.seekg(0, std::ios::beg);
  std::string line;
  while (std::getline(kokkos_config_stream, line)) {
    // Ignore empty lines in the Kokkos output.
    if (line.empty())
      continue;
    // Ignore a specific trailing empty section in the Kokkos output.
    if (kokkos_config_stream.peek() == std::stringstream::traits_type::eof() &&
        line == "Serial Runtime Configuration:") {
      break;
    }
    os << " -> " << line << '\n';
  }
}

int device_id() { return Kokkos::device_id(); }
} // namespace Pepper_kokkos
#endif
