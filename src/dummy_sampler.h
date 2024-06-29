// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PYTHON_SAMPLER
#define PEPPER_PYTHON_SAMPLER

#include "importance_sampler.h"

namespace Pepper {

class DummySampler : public ImportanceSampler {
public:
  DummySampler() {}

  void GeneratePoint(Event_handle&) override {}
  void GenerateWeight(Event_handle&) const override {}
  void AddPoint(Event_handle&) override {}
  void Optimize() override {}
  void WriteOut(const std::string&) override {}
  void ReadIn(const std::string&) override {}
};

} // end of namespace Pepper

#endif
