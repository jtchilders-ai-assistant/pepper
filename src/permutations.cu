// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "permutations.h"
#include "device_permutations.cuh"

const Permutations_t* Permutations::h_or_d() const
{ return d->d; }

void Permutations::initialise_device_data()
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_permutations {*this});
}
