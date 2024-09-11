// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_SAMPLER_H
#define PEPPER_SAMPLER_H

#include <memory>
#include "Kokkos_Core.hpp"

namespace Pepper {

class Python_Interface {
public:
  Python_Interface(int& argc, char** argv);
  ~Python_Interface();
  template<typename MemSpace, typename MemTrait>
  Kokkos::View<double*, MemSpace> evaluate(const Kokkos::View<double*, MemSpace, MemTrait>& x);
  std::string version();

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;
};

} // namespace Pepper

#endif
