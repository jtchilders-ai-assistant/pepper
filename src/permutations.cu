#include "permutations.h"
#include "device_permutations.cuh"

Permutations_t* Permutations::h_or_d()
{ return d->d; }

void Permutations::initialise_device_data()
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_permutations {*this});
}
