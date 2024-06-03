// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_SAMPLER_H
#define PEPPER_SAMPLER_H

#include <memory>
#include "Kokkos_Core.hpp"

namespace Pepper {

class ExternalSampler {

std::string version();

void initialize(int& argc, char** argv);
void initialize(Initialization_settings&);
void finalize();

Kokkos::View<double*> evaluate(const Kokkos::View<double**>& x);

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;

};

} // namespace Pepper

#endif
