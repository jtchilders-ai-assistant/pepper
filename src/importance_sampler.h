// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_IMPORTANCE_SAMPLER
#define PEPPER_IMPORTANCE_SAMPLER

#include "event_handle.h"

namespace Pepper {

class ImportanceSampler {
public:
  ImportanceSampler() = default;
  virtual ~ImportanceSampler() = default;
  
  virtual void GeneratePoint(Event_handle &evt) = 0;
  virtual void GenerateWeight(Event_handle &evt) const = 0;
  virtual void AddPoint(Event_handle &evt) = 0;
  virtual void Optimize() = 0;
  virtual void WriteOut(const std::string &pid) = 0;
  virtual void ReadIn(const std::string &pid) = 0;
};

} // end of namespace Pepper

#endif
