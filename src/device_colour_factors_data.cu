// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "colour_factors.h"
#include "device_colour_factors_data.cuh"

void Device_colour_factors_data_deleter::operator()(
    Device_colour_factors_data* d)
{
  delete d;
}
