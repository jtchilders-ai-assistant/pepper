// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_CUTS_H
#define PEPPER_CUTS_H

#include "config.h"
#include "math.h"
#include <memory>

class Event_data;

namespace detail {
struct Cuts_data {
  double pT_min {30.0};
  double nu_max {5.0};
  double dR_min {0.4};
  double e_cms {14000};
  // invariant mass of lepton pairs
  double ll_m2_min {square(66.0)};
  double ll_m2_max {square(116.0)};
};
} // namespace detail

struct Cuts {
  Cuts(detail::Cuts_data);
  ~Cuts();

  void fill(Event_data&) const;

  void reset_timing() const { kernel_duration = 0.0; }

private:
#if CUDA_FOUND
  detail::Cuts_data* data;
#else
  std::unique_ptr<detail::Cuts_data> data;
#endif

  mutable double kernel_duration {0};
};

#endif
