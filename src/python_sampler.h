// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PYTHON_SAMPLER
#define PEPPER_PYTHON_SAMPLER

#include "importance_sampler.h"

namespace Pepper {

class Python : public ImportanceSampler {
public:
  Python() = default;

  void GeneratePoint(Event_data &evt) override;
  void GenerateWeight(Event_data &evt) override;
  void AddPoint(Event_data &evt) override;
  void Optimize() override;
  void WriteOut(const std::string &pid) override;
  void ReadIn(const std::string &pid) override;

};

} // end of namespace Pepper

#endif
