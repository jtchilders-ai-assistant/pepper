// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "pepper/pepper.h"

#include "print.h"
#include "settings.h"

std::string Pepper::version()
{
  return Msg::version_string();
}

struct Pepper::Initialization_settings::Impl {
  Impl(int _argc, char** _argv)
      : argc {_argc},
        argv {_argv},
        run_settings {std::make_unique<Settings>()}
  {
  }
  int argc {0};
  char** argv {nullptr};
  bool mpi_initialization_enabled {true};
  bool kokkos_initialization_enabled {true};
  std::unique_ptr<Settings> run_settings {nullptr};
};

Pepper::Initialization_settings::Initialization_settings(int argc, char** argv):
  pimpl {std::make_unique<Impl>(argc, argv)}
{
}

void Pepper::Initialization_settings::disable_mpi_initialization()
{
  pimpl->mpi_initialization_enabled = false;
}

void Pepper::Initialization_settings::disable_kokkos_initialization()
{
  pimpl->kokkos_initialization_enabled = false;
}

// This dtor must be defined here (not implicitly in pepper.h), see
// https://stackoverflow.com/questions/34072862/why-is-error-invalid-application-of-sizeof-to-an-incomplete-type-using-uniqu
Pepper::Initialization_settings::~Initialization_settings() = default;

void Pepper::initialize(int argc, char** argv)
{
  Initialization_settings init_settings {argc, argv};
  initialize(init_settings);
}

void Pepper::initialize(const Initialization_settings& init_settings)
{
  (void)init_settings;
  // TODO: initialize MPI and Kokkos, then read settings and create a Generator
  // instance, just as in the main function of Pepper itself
}

void Pepper::finalize()
{
  // TODO: Anything to do here?
}
