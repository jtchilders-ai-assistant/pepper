// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "kokkos.h"
#include "settings.h"
#include "system.h"
#include <iostream>

namespace Pepper_kokkos {

void initialise_and_register_finalise(const Settings& s, int& argc, char* argv[])
{
  // determine the device ID selected by the user
  // and make it available to Kokkos
  if (s.device_id != -1) {
    set_environment_variable(
        "KOKKOS_DEVICE_ID",
        std::to_string(s.device_id +
                       Mpi::rank() * s.device_id_increment_with_mpi_rank));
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

} // namespace Pepper_kokkos
