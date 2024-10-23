// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "kokkos.h"
#include <iostream>

namespace Pepper_kokkos {

void initialise_and_register_finalise(int& argc, char* argv[])
{
  bool kokkos_help_requested {false};
  for (int i {0}; i < argc; ++i) {
    if (strcmp(argv[i], "--kokkos-help") == 0) {
      kokkos_help_requested = true;
      break;
    }
  }
  Kokkos::initialize(argc, argv);
  std::atexit(Kokkos::finalize);
  if (kokkos_help_requested) {
    std::cerr << "Will exit after displaying Kokkos' help. Use `--help` to "
                 "display Pepper's help.\n";
    std::exit(0);
  }
}

} // namespace Pepper_kokkos
